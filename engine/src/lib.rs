//! What the page needs of TinyASR, for JavaScript to call. Files, sound and texts are passed as an address in the memory
//! of this module and a size.

use std::alloc::{Layout, alloc, dealloc};
use std::slice;
use std::str;

use tinyasr::{Bonus, Recognizer};

fn layout(bytes: usize) -> Layout {
    Layout::from_size_align(bytes.max(1), 16).unwrap()
}

/// Memory for JavaScript to write to.
#[unsafe(no_mangle)]
pub extern "C" fn reserve(bytes: usize) -> *mut u8 {
    // SAFETY: the size is never zero.
    unsafe { alloc(layout(bytes)) }
}

/// # Safety
/// The memory comes from `reserve`, with the same size.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn release(address: *mut u8, bytes: usize) {
    unsafe { dealloc(address, layout(bytes)) }
}

/// A recognizer, and the last text and numbers that it made.
pub struct Speech {
    recognizer: Recognizer,
    text: String,
    numbers: Vec<f32>,
}

unsafe fn text<'a>(address: *const u8, bytes: usize) -> &'a str {
    str::from_utf8(unsafe { slice::from_raw_parts(address, bytes) }).unwrap()
}

/// From the contents of a .tzf file, with or without the encoder. Zero if they are damaged.
///
/// # Safety
/// There are so many bytes at this address.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn open(file: *const u8, bytes: usize, encoder: bool) -> Option<Box<Speech>> {
    let file = unsafe { slice::from_raw_parts(file, bytes) };
    Some(Box::new(Speech { recognizer: Recognizer::load(file, encoder).ok()?, text: String::new(), numbers: Vec::new() }))
}

#[unsafe(no_mangle)]
pub extern "C" fn close(speech: Box<Speech>) {
    drop(speech);
}

/// Prepares sound (16 kHz) for the encoder: 80 numbers for every 10 ms.
///
/// # Safety
/// There are so many samples at this address.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn features(speech: &mut Speech, audio: *const f32, samples: usize) {
    speech.numbers = Recognizer::features(unsafe { slice::from_raw_parts(audio, samples) });
}

/// Runs the encoder here, on the CPU, on the features that were made last.
///
/// # Safety
/// There are so many bytes at this address.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn encode(speech: &mut Speech, language: *const u8, bytes: usize) {
    speech.numbers = speech.recognizer.encode(&speech.numbers, unsafe { text(language, bytes) }).unwrap();
}

/// Writes down what is said, from the output of an encoder. Returns how sure it is, as a log-probability. `quick`: with
/// half the work, for a text that will soon be replaced.
///
/// # Safety
/// There are so many numbers and bytes at these addresses.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn decode(
    speech: &mut Speech,
    encoded: *const f32,
    count: usize,
    language: *const u8,
    bytes: usize,
    eager: f32,
    quick: bool,
) -> f32 {
    let encoded = unsafe { slice::from_raw_parts(encoded, count) };
    let (text, sureness) = speech.recognizer.decode(encoded, unsafe { text(language, bytes) }, eager, quick).unwrap();
    speech.text = text;
    sureness
}

/// Terms to prefer from now on, one per line. Afterwards, the text consists of those that the model cannot write, an
/// empty line, and those that are common words in lower case.
///
/// # Safety
/// There are so many bytes at these addresses.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn expect(
    speech: &mut Speech,
    terms: *const u8,
    terms_bytes: usize,
    language: *const u8,
    bytes: usize,
    first: f32,
    next: f32,
    deeper: f32,
    floor: f32,
    pause: u32,
) {
    let terms: Vec<&str> = unsafe { text(terms, terms_bytes) }.lines().collect();
    let language = unsafe { text(language, bytes) };
    let (unknown, ordinary) = speech.recognizer.expect(language, &terms, Bonus { first, next, deeper, floor, pause }).unwrap();
    speech.text = format!("{}\n\n{}", unknown.join("\n"), ordinary.join("\n"));
}

#[unsafe(no_mangle)]
pub extern "C" fn text_address(speech: &Speech) -> *const u8 {
    speech.text.as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn text_bytes(speech: &Speech) -> usize {
    speech.text.len()
}

#[unsafe(no_mangle)]
pub extern "C" fn numbers_address(speech: &Speech) -> *const f32 {
    speech.numbers.as_ptr()
}

#[unsafe(no_mangle)]
pub extern "C" fn numbers_count(speech: &Speech) -> usize {
    speech.numbers.len()
}
