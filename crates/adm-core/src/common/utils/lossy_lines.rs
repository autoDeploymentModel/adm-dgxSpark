//! 子进程日志逐行读取（容错解码）。
//!
//! 为什么不用 `BufRead::lines().map_while(Result::ok)`：
//! `lines()` 遇到第一个非法 UTF-8 字节就返回 `Err(InvalidData)`，`map_while` 会让循环
//! **永久结束**并丢弃管道读端。随后子进程（如 `docker exec` 前端）继续写日志会收到
//! SIGPIPE 被直接杀掉，连带把容器内的推理引擎一起带走——表现为「模型跑着跑着突然退出」。
//!
//! 这里改用 `read_until` + `String::from_utf8_lossy`：非法字节替换为 U+FFFD，读取不中断。

use std::io::{BufRead, BufReader, Read};

/// 逐行产出 `String` 的适配器；非法 UTF-8 用 U+FFFD 替换，行尾 `\r\n` / `\n` 去掉。
pub struct LossyLines<R> {
    reader: R,
    buf: Vec<u8>,
}

impl<R: BufRead> LossyLines<R> {
    pub fn new(reader: R) -> Self {
        Self { reader, buf: Vec::new() }
    }
}

impl<R: Read> LossyLines<BufReader<R>> {
    pub fn from_read(reader: R) -> Self {
        Self::new(BufReader::new(reader))
    }
}

impl<R: BufRead> Iterator for LossyLines<R> {
    type Item = String;

    fn next(&mut self) -> Option<String> {
        self.buf.clear();
        match self.reader.read_until(b'\n', &mut self.buf) {
            Ok(0) => None,
            Ok(_) => Some(
                String::from_utf8_lossy(&self.buf)
                    .trim_end_matches(['\r', '\n'])
                    .to_string(),
            ),
            Err(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::LossyLines;
    use std::io::Cursor;

    #[test]
    fn keeps_reading_after_invalid_utf8() {
        let mut data = b"first\n".to_vec();
        data.extend_from_slice(&[0xff, 0xfe, b'\n']);
        data.extend_from_slice(b"last\r\n");
        let lines: Vec<String> = LossyLines::from_read(Cursor::new(data)).collect();
        assert_eq!(lines.len(), 3, "非法 UTF-8 行不能中断后续读取: {:?}", lines);
        assert_eq!(lines[0], "first");
        assert!(lines[1].contains('\u{FFFD}'), "非法字节应替换为 U+FFFD");
        assert_eq!(lines[2], "last");
    }

    #[test]
    fn empty_input_yields_nothing() {
        let lines: Vec<String> = LossyLines::from_read(Cursor::new(Vec::new())).collect();
        assert!(lines.is_empty());
    }
}
