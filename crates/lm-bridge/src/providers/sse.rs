//! Server-Sent Events: the `data` of the events in a `text/event-stream`
//! body, read from the stream of its bytes.
//!
//! Rusta's chat streams are SSE: frames of `data: {...}` separated by blank
//! lines, `data: [DONE]` at the end, and `: comment` keep-alives on some
//! gateways in between. The rules here are WHATWG's: lines end in CRLF, CR or
//! LF; a line is a comment (starting with `:`), a field — a name, an optional
//! colon and a value with one optional space after the colon — or empty; an
//! empty line dispatches the event its `data:` lines built, their values
//! joined with newlines and the last newline dropped, and an event with no
//! `data:` line is not dispatched, while `data:` with an empty value is.
//! `event`, `id`, `retry` and unknown fields are read past. A leading UTF-8
//! byte order mark is skipped, and the bytes of a character split across
//! chunks are held until the rest arrives. A body that ends before an event's
//! blank line drops that event.
//!
//! The crate this replaces, `eventsource-stream` 0.2.3, panicked on a body
//! that starts with a byte order mark (RUSTSEC-2026-0733) and has no fixed
//! release.

use std::collections::VecDeque;
use std::pin::Pin;

use bytes::Bytes;
use futures::stream::{self, Stream, StreamExt};

/// What reading a body as Server-Sent Events can fail with.
#[derive(Debug)]
pub enum SseError<E> {
    /// The body's bytes are not UTF-8, so nothing after them can be read.
    Utf8(std::str::Utf8Error),
    /// The body's stream itself failed.
    Transport(E),
}

/// The `data` of the events in `raw`, in order: for each, the values of its
/// `data:` lines joined by newlines, without the last line's newline.
pub fn data_events<S, E>(raw: S) -> impl Stream<Item = Result<String, SseError<E>>>
where
    S: Stream<Item = Result<Bytes, E>>,
{
    stream::unfold(Events::new(raw), |mut events| async move {
        let item = events.next_event().await?;
        Some((item, events))
    })
}

/// A body being read: the bytes of a UTF-8 character split across chunks,
/// the parser, and the events not returned yet.
struct Events<S> {
    raw: Pin<Box<S>>,
    /// Bytes of a UTF-8 character split across chunks: held while the rest
    /// arrives.
    pending: Vec<u8>,
    parser: SseParser,
    /// Events the chunks so far completed, waiting to be returned.
    ready: VecDeque<String>,
    /// The last chunk stopped inside bytes that are not UTF-8: the events
    /// before them are returned first, then the error.
    invalid_utf8: Option<std::str::Utf8Error>,
    /// The body has ended or failed: nothing more is read.
    finished: bool,
}

impl<S, E> Events<S>
where
    S: Stream<Item = Result<Bytes, E>>,
{
    fn new(raw: S) -> Self {
        Self {
            raw: Box::pin(raw),
            pending: Vec::new(),
            parser: SseParser::default(),
            ready: VecDeque::new(),
            invalid_utf8: None,
            finished: false,
        }
    }

    /// The next of the body's events, or the error that stops it; `None`
    /// when the body ends.
    async fn next_event(&mut self) -> Option<Result<String, SseError<E>>> {
        loop {
            if let Some(data) = self.ready.pop_front() {
                return Some(Ok(data));
            }
            if let Some(error) = self.invalid_utf8.take() {
                self.finished = true;
                return Some(Err(SseError::Utf8(error)));
            }
            if self.finished {
                return None;
            }
            match self.raw.next().await {
                Some(Ok(bytes)) => self.feed(&bytes),
                Some(Err(error)) => {
                    self.finished = true;
                    return Some(Err(SseError::Transport(error)));
                }
                // An event whose blank line never came is dropped, and a
                // character cut off mid-way with it: the body was cut short,
                // which the caller's check of the finish reason reports.
                None => self.finished = true,
            }
        }
    }

    /// Read one chunk of the body: the valid UTF-8 it completes into the
    /// parser, the events the parser completes into `ready`.
    fn feed(&mut self, bytes: &[u8]) {
        let mut pending = std::mem::take(&mut self.pending);
        pending.extend_from_slice(bytes);
        match std::str::from_utf8(&pending) {
            Ok(text) => self.ready.extend(self.parser.push(text)),
            Err(error) => {
                let valid = error.valid_up_to();
                let text = std::str::from_utf8(&pending[..valid]).expect("a valid prefix");
                self.ready.extend(self.parser.push(text));
                if error.error_len().is_some() {
                    // Not a character split across chunks: the body is not
                    // UTF-8.
                    self.invalid_utf8 = Some(error);
                } else {
                    // From `valid` on are the first bytes of a character the
                    // next chunk completes.
                    pending.drain(..valid);
                    self.pending = pending;
                }
            }
        }
    }
}

/// Where reading a body as SSE stands: the line being read, the data of the
/// event being built, and whether the body's first character (which may be a
/// byte order mark) has been seen.
#[derive(Debug, Default)]
struct SseParser {
    line: String,
    data: String,
    /// The text so far ended in CR: an LF opening the next text completes the
    /// same line ending rather than starting an empty line.
    after_cr: bool,
    /// The first character has been looked at, for a byte order mark.
    began: bool,
}

impl SseParser {
    /// Feed `text`, the next of the body's valid UTF-8: the events it
    /// completes, in order.
    fn push(&mut self, mut text: &str) -> Vec<String> {
        let mut events = Vec::new();
        if !self.began && !text.is_empty() {
            self.began = true;
            // The format allows a byte order mark before the first line.
            text = text.strip_prefix('\u{feff}').unwrap_or(text);
        }
        loop {
            if self.after_cr && !text.is_empty() {
                self.after_cr = false;
                text = text.strip_prefix('\n').unwrap_or(text);
            }
            let Some(end) = text.find(['\r', '\n']) else {
                self.line.push_str(text);
                return events;
            };
            self.line.push_str(&text[..end]);
            let mut rest = &text[end + 1..];
            if text.as_bytes()[end] == b'\r' {
                if let Some(after) = rest.strip_prefix('\n') {
                    rest = after;
                } else if rest.is_empty() {
                    self.after_cr = true;
                }
            }
            self.end_line(&mut events);
            text = rest;
        }
    }

    /// Act on the line its terminator ended: an empty line dispatches the
    /// event its `data:` lines built, a `data:` line adds its value to that
    /// event, and a comment and every other field pass.
    fn end_line(&mut self, events: &mut Vec<String>) {
        let line = std::mem::take(&mut self.line);
        if line.is_empty() {
            if !self.data.is_empty() {
                // The newline after a `data:` line ends the last one.
                self.data.pop();
                events.push(std::mem::take(&mut self.data));
            }
            return;
        }
        if line.starts_with(':') {
            return;
        }
        let (field, value) = match line.split_once(':') {
            Some((field, value)) => (field, value.strip_prefix(' ').unwrap_or(value)),
            None => (line.as_str(), ""),
        };
        if field == "data" {
            self.data.push_str(value);
            self.data.push('\n');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The items of a body delivered as `chunks`, with `()` as the stream's
    /// own error type.
    async fn events(chunks: &[&[u8]]) -> Vec<Result<String, SseError<()>>> {
        let chunks: Vec<Result<Bytes, ()>> = chunks
            .iter()
            .map(|chunk| Ok(Bytes::copy_from_slice(chunk)))
            .collect();
        data_events(stream::iter(chunks)).collect().await
    }

    /// The events of a body delivered as `chunks`, which must all be `Ok`.
    async fn texts(chunks: &[&[u8]]) -> Vec<String> {
        events(chunks)
            .await
            .into_iter()
            .map(Result::unwrap)
            .collect()
    }

    /// An event's data is its `data:` lines joined by newlines, one optional
    /// space after the colon dropped and any other kept.
    #[tokio::test]
    async fn events_are_their_data_lines_joined() {
        let body = b"data: first\ndata: second\n\ndata:third\n\ndata:  spaced\n\n";
        assert_eq!(texts(&[body]).await, ["first\nsecond", "third", " spaced"]);
    }

    /// An event with no `data:` line is not dispatched; `data:` with an empty
    /// value, and `data` with no colon, are events with empty data.
    #[tokio::test]
    async fn an_event_without_data_is_not_dispatched() {
        let body = b": keep-alive\n\nevent: ping\n\ndata:\n\ndata\n\ndata:\ndata:\n\n";
        assert_eq!(texts(&[body]).await, ["", "", "\n"]);
    }

    /// Comments and the other fields pass the data by.
    #[tokio::test]
    async fn comments_and_other_fields_are_read_past() {
        let body = b": test stream\n\ndata: first event\nid: 1\nretry: 3000\nevent: message\nfoo: bar\n\ndata:second\nid\n\n";
        assert_eq!(texts(&[body]).await, ["first event", "second"]);
    }

    /// LF, CRLF and a lone CR each end a line.
    #[tokio::test]
    async fn every_line_ending_ends_a_line() {
        let body = b"data: lf\n\ndata: cr\r\rdata: crlf\r\n\r\ndata: cr\r\ndata: lf\n\n";
        assert_eq!(texts(&[body]).await, ["lf", "cr", "crlf", "cr\nlf"]);
    }

    /// A CRLF split across chunks is one line ending, not a line and an empty
    /// one.
    #[tokio::test]
    async fn a_crlf_split_across_chunks_is_one_line_ending() {
        let chunks: [&[u8]; 5] = [b"data: a\r", b"\n", b"\r", b"\ndata: b\r\n\r", b"\n"];
        assert_eq!(texts(&chunks).await, ["a", "b"]);
    }

    /// The format allows a byte order mark before the first line. The parser
    /// this replaces panicked on one (RUSTSEC-2026-0733).
    #[tokio::test]
    async fn a_leading_byte_order_mark_is_skipped() {
        let bom = b"\xEF\xBB\xBF";
        let whole = [&bom[..], b"data: marked\n\n"].concat();
        assert_eq!(texts(&[&whole]).await, ["marked"]);
        // Even when the chunks split the mark itself.
        assert_eq!(
            texts(&[&bom[..1], &bom[1..], b"data: split\n\n"]).await,
            ["split"]
        );
        assert_eq!(
            texts(&[&bom[..1], &bom[1..2], &bom[2..], b"data: thirds\n\n"]).await,
            ["thirds"]
        );
        // Only at the start: inside the body it is data.
        assert_eq!(texts(&[b"data: a\xEF\xBB\xBFb\n\n"]).await, ["a\u{feff}b"]);
    }

    /// A character split across chunks is joined: its bytes are not read as
    /// text until the last of them arrives.
    #[tokio::test]
    async fn a_character_split_across_chunks_is_joined() {
        let text = "data: caf\u{e9} ok\n\n".as_bytes();
        let at = text.iter().position(|b| *b == 0xC3).expect("é begins") + 1;
        assert_eq!(texts(&[&text[..at], &text[at..]]).await, ["caf\u{e9} ok"]);
    }

    /// A body that ends before an event's blank line loses the event, and the
    /// bytes of a character cut off at its end are dropped with it — not an
    /// error: the body was cut short, which is the caller's incomplete-stream
    /// case to retry.
    #[tokio::test]
    async fn an_event_whose_blank_line_never_came_is_dropped() {
        assert_eq!(texts(&[b"data: whole\n\ndata: cut\n"]).await, ["whole"]);
        assert_eq!(texts(&[b"data: whole\n\n\xE2\x82"]).await, ["whole"]);
    }

    /// Bytes that are not UTF-8 fail the stream: the events before them come
    /// out first, and nothing after them.
    #[tokio::test]
    async fn bytes_that_are_not_utf8_fail_after_the_events_before_them() {
        let items = events(&[b"data: a\n\ndata: b\n\n\xFFdata: c\n\n"]).await;
        assert_eq!(items.len(), 3);
        assert!(matches!(&items[0], Ok(data) if data == "a"));
        assert!(matches!(&items[1], Ok(data) if data == "b"));
        assert!(matches!(&items[2], Err(SseError::Utf8(_))), "{items:?}");
    }

    /// A chunk boundary can fall anywhere: one byte at a time gives the same
    /// events as one piece.
    #[tokio::test]
    async fn a_chunk_boundary_can_fall_anywhere() {
        let body =
            "\u{feff}: hi\r\ndata: caf\u{e9}\r\ndata: two\r\n\r\ndata: x\r\rdata: [DONE]\n\n";
        let whole = texts(&[body.as_bytes()]).await;
        assert_eq!(whole, ["caf\u{e9}\ntwo", "x", "[DONE]"]);
        let bytes: Vec<&[u8]> = body.as_bytes().chunks(1).collect();
        assert_eq!(texts(&bytes).await, whole);
    }

    /// The body stream's own failures come through as they are.
    #[tokio::test]
    async fn a_stream_failure_is_passed_through() {
        let chunks = vec![
            Ok::<_, &str>(Bytes::from_static(b"data: a\n\n")),
            Err("connection reset"),
        ];
        let items: Vec<_> = data_events(stream::iter(chunks)).collect().await;
        assert_eq!(items.len(), 2);
        assert!(matches!(&items[0], Ok(data) if data == "a"));
        assert!(matches!(
            &items[1],
            Err(SseError::Transport("connection reset"))
        ));
    }
}
