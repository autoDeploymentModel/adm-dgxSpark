// G14: a host-to-host mailbox on the RoCE runtime's pinned region (DeepSeek-V4.1's round plan, TF_DSV41_PLAN_LINK=rdma).
//
// Why. Rank 1 starts every serving window late (G14a: its first exchange doorbell ~84-105 us after rank 0's, mean):
// the plan travels over TCP (planlink.TcpLink), i.e. two kernel network stacks and a scheduler wake-up of rank 1's
// thread blocked in recv. Here the plan is an RDMA write + a sequence flag on the same reliable-connected queue pair the
// exchanges use (one-way ~5 us), and rank 1's host spins on the flag in pinned memory (then naps once idle).
//
// Protocol (ONE sender rank, every other rank receives; the plan link is rank 0 -> rank 1):
//   region parts (msg_layout, after the control record): send[MSG_SLOTS] (this rank's outgoing chunks),
//   recv[src][MSG_SLOTS] (NIC-written), flag[src][MSG_SLOTS] (the chunk's sequence, written after it on the same QP),
//   ack[src] (the receiver's consumed count, written by the receiver's proxy).
//   send: a message is cut into chunks of <= MSG_SLOT_BYTES - MSG_HDR bytes; chunk m (m = 1, 2, ...) goes to slot
//     m % MSG_SLOTS once every receiver acked >= m - MSG_SLOTS (credit: the slot is free on every receiver); header
//     {bytes, last, total}; then ctrl[CTRL_MSG_SEQ] = m (release). The proxy thread posts every new m (data + flag).
//   recv: wait flag[src][m % MSG_SLOTS] == m (acquire), copy the chunk out, ctrl[CTRL_MSG_ACK] = m (release): the proxy
//     posts it to the sender's ack[me]. Chunks until ``last``.
// No CUDA, torch or verbs here: tests/test_roce_g14_msg.py compiles it with a plain C++ compiler and plays the proxy.

#pragma once

#include <poll.h>
#include <stdint.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace tfroce {

constexpr int MSG_SLOTS = 8;
constexpr uint64_t MSG_SLOT_BYTES = 64 * 1024;
constexpr uint64_t MSG_HDR = 16;
constexpr uint64_t MSG_STRIDE = 64;           // a flag / ack word each on its own 64-byte line
constexpr int MSG_MAX_PEERS = 16;
enum : int { CTRL_MSG_SEQ = 10, CTRL_MSG_ACK = 11 };   // ctrl words after 0230 / 0350 / 0460's ten

struct MsgHeader {
    uint32_t bytes;     // payload bytes of this chunk (after the header)
    uint32_t last;      // 1: the message's last chunk
    uint32_t total;     // the whole message's bytes (low 32 bits; a check)
    uint32_t pad;
};

struct MsgLayout {
    uint64_t send_off, recv_off, flag_off, ack_off, end;
};

// the mailbox's parts from ``base`` (rounded up to 4 KiB) for ``world`` ranks
inline MsgLayout msg_layout(uint64_t base, int world) {
    MsgLayout L;
    L.send_off = (base + 4095) / 4096 * 4096;
    L.recv_off = L.send_off + MSG_SLOTS * MSG_SLOT_BYTES;
    L.flag_off = L.recv_off + uint64_t(world) * MSG_SLOTS * MSG_SLOT_BYTES;
    L.ack_off = L.flag_off + uint64_t(world) * MSG_SLOTS * MSG_STRIDE;
    L.end = L.ack_off + uint64_t(world) * MSG_STRIDE;
    return L;
}

inline uint64_t msg_now_ns() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return uint64_t(t.tv_sec) * 1000000000ull + uint64_t(t.tv_nsec);
}

inline void msg_relax() {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
    asm volatile("pause" ::: "memory");
#endif
}

class MsgHost {
  public:
    MsgHost(uint8_t *region, uint64_t ctrl_off, uint64_t msg_base, int world, int rank)
        : region_(region), ctrl_off_(ctrl_off), L_(msg_layout(msg_base, world)), world_(world), rank_(rank) {
        if (world < 2 || world > MSG_MAX_PEERS || rank < 0 || rank >= world) {
            throw std::invalid_argument("roce mailbox: bad geometry");
        }
        sent_ = load(ctrl() + CTRL_MSG_SEQ);          // a runtime that sent before continues its sequence
        for (int s = 0; s < MSG_MAX_PEERS; s++) {
            got_[s] = 0;
        }
        got_any_ = load(ctrl() + CTRL_MSG_ACK);
    }

    const MsgLayout &layout() const { return L_; }

    // the whole message, chunked; false on a credit timeout (a receiver that stopped consuming)
    bool send(const uint8_t *data, uint64_t n, double timeout_s) {
        const uint64_t room = MSG_SLOT_BYTES - MSG_HDR;
        uint64_t off = 0;
        do {
            const uint64_t take = n - off < room ? n - off : room;
            const uint32_t m = sent_ + 1;
            const uint64_t t0 = msg_now_ns();
            while (!credit(m)) {
                if (timeout_s > 0 && double(msg_now_ns() - t0) * 1e-9 > timeout_s) {
                    return false;
                }
                msg_relax();
            }
            uint8_t *slot = region_ + L_.send_off + uint64_t(m % MSG_SLOTS) * MSG_SLOT_BYTES;
            MsgHeader h{uint32_t(take), off + take == n ? 1u : 0u, uint32_t(n), 0u};
            memcpy(slot, &h, sizeof(h));
            if (take) {
                memcpy(slot + MSG_HDR, data + off, take);
            }
            __atomic_store_n(ctrl() + CTRL_MSG_SEQ, m, __ATOMIC_RELEASE);
            sent_ = m;
            off += take;
        } while (off < n);
        return true;
    }

    // the next message from ``src``: spin ``spin_ns`` after each chunk's wait starts, then nap ``nap_ns`` at a time;
    // ``fd`` >= 0: a stream socket to the sender, polled while napping (closed -> throw); ``timeout_s`` > 0: throw after it
    std::vector<uint8_t> recv(int src, uint64_t spin_ns, uint64_t nap_ns, int fd, double timeout_s) {
        if (src < 0 || src >= world_ || src == rank_) {
            throw std::invalid_argument("roce mailbox: bad source rank");
        }
        std::vector<uint8_t> out;
        while (true) {
            const uint32_t m = got_any_ + 1;
            wait(src, m, spin_ns, nap_ns, fd, timeout_s);
            const uint8_t *slot = region_ + L_.recv_off + (uint64_t(src) * MSG_SLOTS + m % MSG_SLOTS) * MSG_SLOT_BYTES;
            MsgHeader h;
            memcpy(&h, slot, sizeof(h));
            if (h.bytes > MSG_SLOT_BYTES - MSG_HDR) {
                throw std::runtime_error("roce mailbox: a chunk header of " + std::to_string(h.bytes) + " bytes");
            }
            out.insert(out.end(), slot + MSG_HDR, slot + MSG_HDR + h.bytes);
            got_any_ = m;
            got_[src] = m;
            __atomic_store_n(ctrl() + CTRL_MSG_ACK, m, __ATOMIC_RELEASE);    // the proxy acks it to the sender
            if (h.last) {
                if (uint32_t(out.size()) != h.total) {
                    throw std::runtime_error("roce mailbox: message of " + std::to_string(out.size()) +
                                             " bytes, header says " + std::to_string(h.total));
                }
                return out;
            }
        }
    }

    uint32_t sent() const { return sent_; }
    uint32_t received() const { return got_any_; }

    // the address of flag[src][slot] / recv[src][slot] / ack[r] (the proxy's and the test peer's view)
    uint64_t flag_off(int src, int slot) const { return L_.flag_off + (uint64_t(src) * MSG_SLOTS + slot) * MSG_STRIDE; }
    uint64_t recv_off(int src, int slot) const {
        return L_.recv_off + (uint64_t(src) * MSG_SLOTS + slot) * MSG_SLOT_BYTES;
    }
    uint64_t ack_off(int r) const { return L_.ack_off + uint64_t(r) * MSG_STRIDE; }

  private:
    uint32_t *ctrl() const { return reinterpret_cast<uint32_t *>(region_ + ctrl_off_); }

    static uint32_t load(const uint32_t *p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }

    bool credit(uint32_t m) const {
        if (m <= uint32_t(MSG_SLOTS)) {
            return true;
        }
        for (int r = 0; r < world_; r++) {
            if (r == rank_) {
                continue;
            }
            const uint32_t a = load(reinterpret_cast<const uint32_t *>(region_ + ack_off(r)));
            if (int32_t(a - (m - MSG_SLOTS)) < 0) {
                return false;
            }
        }
        return true;
    }

    void wait(int src, uint32_t m, uint64_t spin_ns, uint64_t nap_ns, int fd, double timeout_s) {
        const uint32_t *flag = reinterpret_cast<const uint32_t *>(region_ + flag_off(src, int(m % MSG_SLOTS)));
        const uint64_t t0 = msg_now_ns();
        uint32_t polls = 0;
        while (load(flag) != m) {
            if ((++polls & 255u) != 0u) {
                msg_relax();
                continue;
            }
            const uint64_t t = msg_now_ns();
            if (timeout_s > 0 && double(t - t0) * 1e-9 > timeout_s) {
                throw std::runtime_error("roce mailbox: no message from rank " + std::to_string(src) + " in " +
                                         std::to_string(timeout_s) + " s");
            }
            if (t - t0 < spin_ns) {
                continue;
            }
            if (fd >= 0) {                              // napping: is the sender still there?
                pollfd p{fd, POLLIN, 0};
                if (::poll(&p, 1, 0) > 0) {
                    char c;
                    const ssize_t k = ::recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
                    if (k == 0 || (p.revents & (POLLHUP | POLLERR))) {
                        throw std::runtime_error("plan link: rank " + std::to_string(src) + " closed the connection");
                    }
                }
            }
            const timespec nap = {0, long(nap_ns)};
            nanosleep(&nap, nullptr);
        }
    }

    uint8_t *region_;
    uint64_t ctrl_off_;
    MsgLayout L_;
    int world_, rank_;
    uint32_t sent_ = 0;
    uint32_t got_any_ = 0;
    uint32_t got_[MSG_MAX_PEERS];
};

}  // namespace tfroce
