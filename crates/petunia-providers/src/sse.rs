// SPDX-License-Identifier: MIT OR Apache-2.0

/// Incremental Server-Sent Events (SSE) parser supporting arbitrary chunk boundaries and LF/CRLF.
#[derive(Debug, Default)]
pub struct SseParser {
    buf: Vec<u8>,
    event_name: Option<String>,
    data_lines: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseFrame {
    pub event: Option<String>,
    pub data: String,
}

impl SseParser {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_bytes(&mut self, chunk: &[u8]) -> Vec<SseFrame> {
        self.buf.extend_from_slice(chunk);
        let mut frames = Vec::new();

        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let mut line_bytes = self.buf.drain(..=pos).collect::<Vec<u8>>();
            if line_bytes.last() == Some(&b'\n') {
                line_bytes.pop();
            }
            if line_bytes.last() == Some(&b'\r') {
                line_bytes.pop();
            }
            let line = String::from_utf8_lossy(&line_bytes);
            if line.is_empty() {
                if !self.data_lines.is_empty() {
                    frames.push(SseFrame {
                        event: self.event_name.take(),
                        data: self.data_lines.join("\n"),
                    });
                    self.data_lines.clear();
                } else {
                    self.event_name = None;
                }
                continue;
            }
            if line.starts_with(':') {
                continue;
            }
            if let Some(rest) = line.strip_prefix("event:") {
                self.event_name = Some(rest.trim_start().to_string());
            } else if let Some(rest) = line.strip_prefix("data:") {
                self.data_lines.push(rest.trim_start().to_string());
            }
        }
        frames
    }

    pub fn finish(&mut self) -> Vec<SseFrame> {
        if !self.buf.is_empty() {
            let mut trailing = self.push_bytes(b"\n\n");
            if !self.data_lines.is_empty() {
                trailing.push(SseFrame {
                    event: self.event_name.take(),
                    data: self.data_lines.join("\n"),
                });
                self.data_lines.clear();
            }
            trailing
        } else if !self.data_lines.is_empty() {
            let frame = SseFrame {
                event: self.event_name.take(),
                data: self.data_lines.join("\n"),
            };
            self.data_lines.clear();
            vec![frame]
        } else {
            Vec::new()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_split_chunks_and_crlf() {
        let mut p = SseParser::new();
        assert!(p.push_bytes(b"event: message_start\r\nda").is_empty());
        let f1 = p.push_bytes(b"ta: {\"a\":1}\r\ndata: {\"b\":2}\r\n\r\n");
        assert_eq!(f1.len(), 1);
        assert_eq!(f1[0].event.as_deref(), Some("message_start"));
        assert_eq!(f1[0].data, "{\"a\":1}\n{\"b\":2}");
    }
}
