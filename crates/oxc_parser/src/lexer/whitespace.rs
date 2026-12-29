use crate::config::LexerConfig as Config;

use super::{
    Kind, Lexer, PendingToken, SourcePosition, Token, byte_handlers,
    identifier::is_identifier_start_ascii_byte,
    search::{SafeByteMatchTable, byte_search, matches_any, prefix_len, safe_byte_match_table},
};

static NOT_REGULAR_WHITESPACE_TABLE: SafeByteMatchTable =
    safe_byte_match_table!(|b| !matches!(b, b' ' | b'\t'));

impl<'a, C: Config> Lexer<'a, C> {
    pub(super) fn whitespace_handler(&mut self) -> Kind {
        // Single spaces between tokens are consumed directly by `read_next_token`.
        // Scan additional spaces and tabs in one pass to avoid repeated token-loop
        // checks, token-start updates, and indirect byte-handler calls.
        // Leave line breaks and irregular whitespace to their handlers, which
        // update newline state and record trivia.
        byte_search! {
            lexer: self,
            table: NOT_REGULAR_WHITESPACE_TABLE,
            handle_eof: 0,
        };

        Kind::Skip
    }

    /// Skip regular whitespace after a line break, returning the next byte or `None` at EOF.
    pub(super) fn line_break_handler(&mut self) -> Option<u8> {
        self.pending.set_is_on_new_line();
        self.trivia_builder.handle_newline(&mut self.pending);

        self.skip_line_whitespace(self.source.position())
    }

    #[inline]
    fn skip_line_whitespace(&mut self, start: SourcePosition<'a>) -> Option<u8> {
        let bytes = self.source.str_from_pos_to_end(start).as_bytes();
        let n = prefix_len(bytes, |b| matches_any(b, *b" \t\r\n"));
        // SAFETY: Only ASCII whitespace was skipped, so the end of this prefix is
        // in bounds and on a UTF-8 character boundary.
        self.source.set_position(unsafe { start.add(n) });
        bytes.get(n).copied()
    }

    /// Read the next token, where the first trivia seen since the previous token is the line break
    /// at `pos`.
    ///
    /// A line break is usually followed by indentation, then a keyword, an identifier or `}`.
    /// Those tokens are finished here, without the work which `finish_next_inner` does
    /// for flags and comments. All that needs to be recorded is that they are on a new line.
    ///
    /// # SAFETY
    /// * `pos` must be the position of a `\r` or `\n` byte.
    /// * No trivia must have been seen since the previous token, other than one space.
    #[expect(clippy::inline_always)]
    #[inline(always)]
    pub(super) unsafe fn line_break_token(&mut self, pos: SourcePosition<'a>) -> Token {
        // SAFETY: Caller guarantees `pos` is the position of an ASCII byte
        let after_line_break = unsafe { pos.add(1) };

        #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
        let (byte, window) = {
            let bytes = self.source.str_from_pos_to_end(after_line_break).as_bytes();
            if let Some(chunk) = bytes.first_chunk::<32>()
                && let (indent, end) = indent_and_name(chunk)
                && indent < 16
            {
                // SAFETY: All skipped bytes are ASCII indentation.
                self.source.set_position(unsafe { after_line_break.add(indent) });
                (chunk[indent], Some((chunk, indent, end)))
            } else {
                (self.skip_line_whitespace(after_line_break).unwrap_or(b' '), None)
            }
        };
        #[cfg(not(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        )))]
        let byte = self.skip_line_whitespace(after_line_break).unwrap_or(b' ');
        let pos = self.source.position();

        if is_identifier_start_ascii_byte(byte) {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
            if let Some((chunk, indent, end)) = window
                && end < 16
                && chunk[end].is_ascii()
                && chunk[end] != b'\\'
            {
                let len = end - indent;
                let word = chunk[indent..].first_chunk::<17>().unwrap();
                let kind =
                    super::keyword::masked(word, len, u64::MAX >> (8 * 8usize.saturating_sub(len)));
                // SAFETY: The entire skipped identifier is ASCII.
                let end = unsafe { pos.add(len) };
                self.source.set_position(end);
                return self.finish_fresh_token_on_new_line(kind, pos, end);
            }
            // Keywords are more common than identifiers at the start of a line,
            // so check for a keyword whatever the first letter is.
            // SAFETY: `byte` is the byte at `pos`, and it is ASCII
            return unsafe { self.identifier_token::<true, true>(pos) };
        }

        if let Some(kind) = byte_handlers::single_byte_token(byte) {
            // SAFETY: `byte` is the byte at `pos`, and single-byte tokens are ASCII
            let end = unsafe { pos.add(1) };
            self.source.set_position(end);
            return self.finish_fresh_token_on_new_line(kind, pos, end);
        }

        // Strings, comments, and everything else.
        // SAFETY: `pos` is the current position of source. `byte` is the byte at `pos`,
        // or a space if `pos` is the end of source.
        unsafe { self.next_token_after_line_break(pos, byte) }
    }

    /// Read the next token, where the first trivia seen since the previous token is line breaks
    /// and regular whitespace, and they are followed by `byte` at `pos`, which does not start
    /// an identifier or a single-byte token.
    ///
    /// This is not inlined into `line_break_token`, so the tokens which that finishes do not pay
    /// for the stack frame which this requires.
    ///
    /// # SAFETY
    /// * `pos` must be the current position of source.
    /// * `byte` must be the byte at `pos`, or a space if `pos` is the end of source.
    #[inline(never)]
    unsafe fn next_token_after_line_break(&mut self, pos: SourcePosition<'a>, byte: u8) -> Token {
        debug_assert_eq!(pos, self.source.position());
        debug_assert_eq!(self.pending, PendingToken::NONE);

        // A string which starts a line is usually an element of an array, or a directive
        let plain_string = match byte {
            // SAFETY: `byte` is the byte at `pos`, and it is `"`
            b'"' => Some(unsafe { self.read_plain_string_literal_double_quote(pos) }),
            // SAFETY: `byte` is the byte at `pos`, and it is `'`
            b'\'' => Some(unsafe { self.read_plain_string_literal_single_quote(pos) }),
            _ => None,
        };
        if let Some(Ok(end)) = plain_string {
            return self.finish_fresh_token_on_new_line(Kind::Str, pos, end);
        }

        // No trivia was seen before the line break, so this is all that needs to be recorded
        self.pending = PendingToken::AFTER_LINE_BREAK;

        if let Some(Err(next_byte)) = plain_string {
            // SAFETY: `byte` is the byte at `pos`, and it is the quote which the method called
            // is for. Position of source has not been altered since the plain string was read.
            return unsafe {
                if byte == b'"' {
                    self.string_token_rest_double_quote(pos, next_byte)
                } else {
                    self.string_token_rest_single_quote(pos, next_byte)
                }
            };
        }

        // Comments, and everything else
        self.next_token_after_trivia()
    }
}

/// Independent whitespace and identifier tests on one unshifted load.
#[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
// Keep both masks available to the line-start handler.
#[inline(always)]
fn indent_and_name(chunk: &[u8; 32]) -> (usize, usize) {
    use std::arch::aarch64::*;

    const HI: [u8; 16] = [0, 0, 1, 2, 4, 8, 4, 16, 0, 0, 0, 0, 0, 0, 0, 0];
    const LO: [u8; 16] = [26, 30, 30, 30, 31, 30, 30, 30, 30, 30, 28, 4, 4, 4, 4, 12];
    // SAFETY: All three loads have at least 16 accessible bytes. NEON is enabled.
    let (ws, id) = unsafe {
        let v = vld1q_u8(chunk.as_ptr());
        let hi = vqtbl1q_u8(vld1q_u8(HI.as_ptr()), vshrq_n_u8::<4>(v));
        let lo = vqtbl1q_u8(vld1q_u8(LO.as_ptr()), vandq_u8(v, vdupq_n_u8(15)));
        // TAB and CR differ only at bit 2.
        let folded = vandq_u8(v, vdupq_n_u8(!4));
        let tab_or_cr = vceqq_u8(folded, vdupq_n_u8(b'\t'));
        let space = vceqq_u8(v, vdupq_n_u8(b' '));
        let line = vceqq_u8(v, vdupq_n_u8(b'\n'));
        let blanks = vorrq_u8(tab_or_cr, vorrq_u8(space, line));
        let pack = |x| {
            let v = vshrn_n_u16::<4>(vreinterpretq_u16_u8(x));
            vget_lane_u64::<0>(vreinterpret_u64_u8(v))
        };
        (pack(blanks), pack(vtstq_u8(hi, lo)))
    };
    // Only bridge the initial whitespace run. Whitespace later in the
    // chunk ends a name and must not bridge two adjacent identifiers.
    let leading = ws & !ws.wrapping_add(1);
    ((ws.trailing_ones() / 4) as usize, ((id | leading).trailing_ones() / 4) as usize)
}

#[cfg(all(test, target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
#[test]
fn exact_indent_and_name() {
    for first in 0..=16 {
        for i in 0..16 {
            for b in u8::MIN..=u8::MAX {
                let mut bytes = [b'a'; 32];
                bytes[..first].fill(b' ');
                bytes[i] = b;
                let ws = bytes[..16]
                    .iter()
                    .take_while(|&&x| matches!(x, b'\t' | b'\r' | b'\n' | b' '))
                    .count();
                let tail = bytes[ws..16]
                    .iter()
                    .take_while(|&&x| x.is_ascii_alphanumeric() || matches!(x, b'_' | b'$'))
                    .count();
                assert_eq!(indent_and_name(&bytes), (ws, ws + tail));
            }
        }
    }
}
