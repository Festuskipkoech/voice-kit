//! Turns a stream of LLM tokens into speakable chunks for TTS.
//!
//! Rules, in the order they are applied on every `push`:
//!
//! 1. A newline ends a chunk. Every completed line is emitted at once, split
//!    into sentences if it holds more than one.
//! 2. A line that starts with a list marker ("1.", "2)", "-", "*") is kept
//!    whole, so the number never gets spoken as a sentence of its own and never
//!    ends up attached to the previous item.
//! 3. In the line still being written, sentencex decides where sentences end.
//!    A sentence is released once the next one has started, because only then
//!    is the boundary certain ("Dr." versus "Dr. Smith").
//! 4. If the pending text reaches `HARD_CAP` bytes without a boundary it is cut
//!    at the last clause punctuation or space, never inside a word, because
//!    tokens are sub-word pieces and the buffer can end mid-word.
//!
//! One optional rule applies only to the first chunk of a reply (see
//! `SentenceBuffer::with_first_clause`): once the pending text holds enough
//! characters, it is released at its first clause mark (comma, semicolon,
//! colon or dash followed by a space), so speech can start before the first
//! sentence is finished.

use sentencex::{get_sentence_boundaries, segment};

const HARD_CAP: usize = 200;
/// A clause break only counts if it leaves at least this much in the chunk.
const CLAUSE_MIN: usize = HARD_CAP / 2;

/// Accumulates LLM tokens and flushes complete sentences to TTS.
pub struct SentenceBuffer {
    buf: String,
    /// Characters the first chunk needs before it may end at a clause mark.
    /// 0 means the first chunk always waits for a sentence boundary.
    first_clause_min: usize,
    /// True once this reply has produced a chunk.
    emitted: bool,
}

impl SentenceBuffer {
    /// Every chunk ends at a sentence boundary.
    pub fn new() -> Self {
        Self::with_first_clause(0)
    }

    /// Like `new`, but the first chunk of a reply may end at its first clause
    /// mark once it holds at least `min_chars` characters. 0 turns this off.
    pub fn with_first_clause(min_chars: usize) -> Self {
        Self {
            buf: String::new(),
            first_clause_min: min_chars,
            emitted: false,
        }
    }

    /// Append a token. Returns any chunks that are ready for TTS.
    pub fn push(&mut self, token: &str) -> Vec<String> {
        self.buf.push_str(token);
        self.extract()
    }

    /// Drain remaining text at end of generation.
    pub fn flush(&mut self) -> Option<String> {
        let text = self.buf.trim().to_string();
        self.buf.clear();
        self.emitted = false;
        if text.is_empty() { None } else { Some(text) }
    }

    fn extract(&mut self) -> Vec<String> {
        let mut ready: Vec<String> = Vec::new();

        // Rule 1: completed lines.
        while let Some(nl) = self.buf.find('\n') {
            let line: String = self.buf.drain(..=nl).collect();
            push_line(line.trim(), &mut ready);
        }

        // Rules 2 and 3: the line still being written.
        if !starts_with_list_marker(&self.buf) {
            let (sentences, tail_start) = {
                let bounds = get_sentence_boundaries("en", &self.buf);
                if bounds.len() < 2 {
                    (Vec::new(), 0)
                } else {
                    let last = bounds.len() - 1;
                    let done: Vec<String> = bounds[..last]
                        .iter()
                        .map(|b| b.text.trim())
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .collect();
                    (done, bounds[last].start_byte)
                }
            };
            if tail_start > 0 {
                self.buf.drain(..tail_start);
            }
            ready.extend(sentences);
        }

        // First chunk only: release the first clause of the reply early.
        if ready.is_empty()
            && !self.emitted
            && !starts_with_list_marker(&self.buf)
            && let Some(cut) = first_clause_cut(&self.buf, self.first_clause_min)
        {
            let head = self.buf[..cut].trim().to_string();
            let rest = self.buf[cut..].trim_start().to_string();
            self.buf = rest;
            if !head.is_empty() {
                ready.push(head);
            }
        }

        // Rule 4: run-on text with no boundary.
        while self.buf.len() >= HARD_CAP {
            if let Some(chunk) = self.cap_cut() {
                ready.push(chunk);
            }
        }

        if !ready.is_empty() {
            self.emitted = true;
        }
        ready
    }

    /// Cut the buffer at the best place below the cap. Always shrinks the
    /// buffer, so the caller's loop terminates.
    fn cap_cut(&mut self) -> Option<String> {
        let (head, rest) = match best_cut(&self.buf) {
            Some(i) => (
                self.buf[..i].to_string(),
                self.buf[i..].trim_start().to_string(),
            ),
            // No usable break at all (one giant word): emit everything.
            None => (std::mem::take(&mut self.buf), String::new()),
        };
        self.buf = rest;
        let head = head.trim().to_string();
        if head.is_empty() { None } else { Some(head) }
    }
}

impl Default for SentenceBuffer {
    fn default() -> Self {
        Self::new()
    }
}

/// Byte index just after the first clause mark ("," ";" ":" or a dash) that
/// is followed by whitespace, provided at least `min_chars` characters come
/// before the whitespace. The whitespace requirement means the clause is
/// known to be finished, and keeps "1,000" and "10:30" in one piece.
/// Returns `None` when `min_chars` is 0.
fn first_clause_cut(buf: &str, min_chars: usize) -> Option<usize> {
    if min_chars == 0 {
        return None;
    }
    let mut prev: Option<(usize, char)> = None;
    // `seen` is the number of characters before the current one.
    for (seen, (i, c)) in buf.char_indices().enumerate() {
        if c.is_whitespace()
            && let Some((pi, pc)) = prev
            && is_clause_mark(pc)
            && seen >= min_chars
        {
            return Some(pi + pc.len_utf8());
        }
        prev = Some((i, c));
    }
    None
}

fn is_clause_mark(c: char) -> bool {
    matches!(c, ',' | ';' | ':' | '\u{2013}' | '\u{2014}')
}

fn push_line(line: &str, ready: &mut Vec<String>) {
    if line.is_empty() {
        return;
    }
    if starts_with_list_marker(line) {
        ready.push(line.to_string());
        return;
    }
    for seg in segment("en", line) {
        let s = seg.trim();
        if !s.is_empty() {
            ready.push(s.to_string());
        }
    }
}

/// Byte index at which to cut an over-long buffer: just after the last
/// "," ";" ":" that is followed by whitespace (and leaves a decent-sized
/// chunk), otherwise at the last whitespace.
fn best_cut(buf: &str) -> Option<usize> {
    let mut clause = None;
    let mut space = None;
    let mut prev: Option<(usize, char)> = None;

    for (i, c) in buf.char_indices() {
        if c.is_whitespace() {
            space = Some(i);
            if let Some((pi, pc)) = prev
                && matches!(pc, ',' | ';' | ':')
                && pi + 1 >= CLAUSE_MIN
            {
                clause = Some(pi + 1);
            }
        }
        prev = Some((i, c));
    }
    clause.or(space)
}

/// True if `text` begins with "1.", "12)", "-", "*" or a bullet followed by a
/// space or the end of the text (a marker whose item has not arrived yet).
fn starts_with_list_marker(text: &str) -> bool {
    let mut chars = text.trim_start().chars();
    match chars.next() {
        Some('-' | '*' | '\u{2022}') => matches!(chars.next(), None | Some(' ') | Some('\t')),
        Some(c) if c.is_ascii_digit() => {
            let mut digits = 1;
            loop {
                match chars.next() {
                    Some(d) if d.is_ascii_digit() => {
                        digits += 1;
                        if digits > 3 {
                            return false;
                        }
                    }
                    Some('.' | ')') => {
                        return matches!(chars.next(), None | Some(' ') | Some('\t'));
                    }
                    _ => return false,
                }
            }
        }
        _ => false,
    }
}
