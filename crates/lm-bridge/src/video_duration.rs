//! How long a video lasts, read from its container's header without decoding
//! a frame.
//!
//! Kimi limits the seconds of video one request may carry, so the length has
//! to be known before a video is sent. Four container families say it in a
//! header field: MP4 and its relatives (MOV, M4V, 3GP), Matroska and WebM,
//! AVI, and FLV. An MPEG program stream has no such field, and a damaged file
//! may lack it; the length is then unknown.

/// The length in seconds of the video in `bytes`, or `None` when its container
/// does not say or is not one Rusta reads.
#[must_use]
pub fn video_seconds(bytes: &[u8]) -> Option<f64> {
    let seconds = if bytes.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) {
        matroska_seconds(bytes)
    } else if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"AVI ") {
        avi_seconds(bytes)
    } else if bytes.starts_with(b"FLV") {
        flv_seconds(bytes)
    } else {
        mp4_seconds(bytes)
    }?;
    (seconds.is_finite() && seconds > 0.0).then_some(seconds)
}

/// The unsigned big-endian integer of 1 to 8 bytes at `at`.
fn uint(bytes: &[u8], at: usize, len: usize) -> Option<u64> {
    let field = bytes.get(at..at.checked_add(len)?)?;
    Some(field.iter().fold(0, |n, byte| (n << 8) | u64::from(*byte)))
}

/// The payload of the first box called `name` among the boxes in `bytes`.
fn mp4_box<'a>(bytes: &'a [u8], name: &[u8; 4]) -> Option<&'a [u8]> {
    let mut at = 0usize;
    loop {
        let size = uint(bytes, at, 4)?;
        let kind = bytes.get(at + 4..at + 8)?;
        // A size of 1 puts the real one in the next eight bytes; a size of 0
        // is a box that runs to the end of the file.
        let (header, size) = match size {
            1 => (16, usize::try_from(uint(bytes, at + 8, 8)?).ok()?),
            0 => (8, bytes.len() - at),
            size => (8, usize::try_from(size).ok()?),
        };
        if size < header {
            return None;
        }
        let end = at.checked_add(size)?;
        if kind == name {
            return bytes.get(at + header..end.min(bytes.len()));
        }
        at = end;
    }
}

/// MP4: `moov/mvhd` holds the time scale and the duration in its units. A
/// fragmented file may leave that at 0 and say it in `moov/mvex/mehd`.
#[allow(clippy::cast_precision_loss)]
fn mp4_seconds(bytes: &[u8]) -> Option<f64> {
    let moov = mp4_box(bytes, b"moov")?;
    let mvhd = mp4_box(moov, b"mvhd")?;
    // Version 1 widens the two timestamps before the scale, and the duration.
    let (scale_at, wide) = if *mvhd.first()? == 1 {
        (20, 8)
    } else {
        (12, 4)
    };
    let scale = uint(mvhd, scale_at, 4).filter(|scale| *scale > 0)?;
    let known = |units: &u64| *units > 0 && *units != u64::MAX && *units != u64::from(u32::MAX);
    let units = uint(mvhd, scale_at + 4, wide).filter(known).or_else(|| {
        let mehd = mp4_box(mp4_box(moov, b"mvex")?, b"mehd")?;
        let wide = if *mehd.first()? == 1 { 8 } else { 4 };
        uint(mehd, 4, wide).filter(known)
    })?;
    Some(units as f64 / scale as f64)
}

/// An EBML variable-length number at `at`, with its length in bytes: with its
/// marker bit for an element id, without it for a size. `None` stands for the
/// size of an element whose length was not known when it was written.
fn ebml_number(bytes: &[u8], at: usize, keep_marker: bool) -> Option<(Option<u64>, usize)> {
    let first = *bytes.get(at)?;
    let len = first.leading_zeros() as usize + 1;
    if len > 8 {
        return None;
    }
    let raw = uint(bytes, at, len)?;
    if keep_marker {
        return Some((Some(raw), len));
    }
    let mask = (1u64 << (7 * len)) - 1;
    let value = raw & mask;
    Some(((value != mask).then_some(value), len))
}

/// The payload of the first element with `id` among the elements in `bytes`.
fn ebml_element(bytes: &[u8], id: u64) -> Option<&[u8]> {
    let mut at = 0usize;
    loop {
        let (found, id_len) = ebml_number(bytes, at, true)?;
        let (size, size_len) = ebml_number(bytes, at + id_len, false)?;
        let start = at + id_len + size_len;
        let end = match size {
            Some(size) => start.checked_add(usize::try_from(size).ok()?)?,
            None => bytes.len(),
        };
        if found == Some(id) {
            return bytes.get(start..end.min(bytes.len()));
        }
        at = end;
    }
}

/// Matroska and WebM: `Segment/Info` holds the duration in units of the time
/// scale, itself in nanoseconds and a millisecond unless it says otherwise.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn matroska_seconds(bytes: &[u8]) -> Option<f64> {
    const SEGMENT: u64 = 0x1853_8067;
    const INFO: u64 = 0x1549_A966;
    const TIMESTAMP_SCALE: u64 = 0x2A_D7B1;
    const DURATION: u64 = 0x4489;
    let info = ebml_element(ebml_element(bytes, SEGMENT)?, INFO)?;
    let scale = ebml_element(info, TIMESTAMP_SCALE)
        .filter(|field| field.len() <= 8)
        .and_then(|field| uint(field, 0, field.len()))
        .unwrap_or(1_000_000);
    let duration = ebml_element(info, DURATION)?;
    let units = match duration.len() {
        4 => f64::from(f32::from_bits(uint(duration, 0, 4)? as u32)),
        8 => f64::from_bits(uint(duration, 0, 8)?),
        _ => return None,
    };
    Some(units * scale as f64 / 1e9)
}

/// AVI: the main header, `avih`, holds the microseconds a frame lasts and how
/// many frames there are. It opens the file's first list, `hdrl`.
fn avi_seconds(bytes: &[u8]) -> Option<f64> {
    let hdrl = bytes.get(12..)?;
    if !hdrl.starts_with(b"LIST")
        || hdrl.get(8..12) != Some(b"hdrl")
        || hdrl.get(12..16) != Some(b"avih")
    {
        return None;
    }
    let field = |at: usize| -> Option<u32> {
        Some(u32::from_le_bytes(hdrl.get(at..at + 4)?.try_into().ok()?))
    };
    let (micros_per_frame, frames) = (field(20)?, field(36)?);
    Some(f64::from(micros_per_frame) * f64::from(frames) / 1e6)
}

/// FLV: the script tag that opens the stream, `onMetaData`, lists its values
/// by name, `duration` among them as a big-endian double.
fn flv_seconds(bytes: &[u8]) -> Option<f64> {
    /// The metadata is the first tag, so it is not looked for further in.
    const SEARCHED: usize = 64 * 1024;
    /// The name's length, the name, then the marker of a number.
    const FIELD: &[u8] = b"\x00\x08duration\x00";
    let head = &bytes[..bytes.len().min(SEARCHED)];
    let at = head
        .windows(FIELD.len())
        .position(|window| window == FIELD)?;
    uint(head, at + FIELD.len(), 8).map(f64::from_bits)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn mp4_box_of(name: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let size = u32::try_from(payload.len() + 8).unwrap();
        [&size.to_be_bytes(), name.as_slice(), payload].concat()
    }

    /// A version 0 `mvhd` of `units` at `scale` to the second.
    fn mvhd(scale: u32, units: u32) -> Vec<u8> {
        let payload = [&[0; 12][..], &scale.to_be_bytes(), &units.to_be_bytes()].concat();
        mp4_box_of(b"mvhd", &payload)
    }

    /// An MP4 that lasts `seconds`: no media, only the headers that say so.
    pub(crate) fn mp4_lasting(seconds: u32) -> Vec<u8> {
        [
            mp4_box_of(b"ftyp", b"isom\0\0\0\0"),
            mp4_box_of(b"mdat", &[0; 32]),
            mp4_box_of(b"moov", &mvhd(1_000, seconds * 1_000)),
        ]
        .concat()
    }

    #[test]
    fn an_mp4_says_its_length_in_its_movie_header() {
        assert_eq!(video_seconds(&mp4_lasting(90)), Some(90.0));

        let wide = [
            &[1u8, 0, 0, 0][..],
            &[0; 16],
            &600u32.to_be_bytes(),
            &45_000u64.to_be_bytes(),
        ]
        .concat();
        let moov = mp4_box_of(b"moov", &mp4_box_of(b"mvhd", &wide));
        assert_eq!(video_seconds(&moov), Some(75.0));
    }

    /// A fragmented file's movie header may say 0, and its extends header
    /// the length.
    #[test]
    fn a_fragmented_mp4_says_its_length_in_its_extends_header() {
        let mehd = mp4_box_of(b"mehd", &[&[0; 4][..], &12_000u32.to_be_bytes()].concat());
        let moov = [mvhd(1_000, 0), mp4_box_of(b"mvex", &mehd)].concat();
        assert_eq!(video_seconds(&mp4_box_of(b"moov", &moov)), Some(12.0));
        let unsaid = mp4_box_of(b"moov", &mvhd(1_000, 0));
        assert_eq!(video_seconds(&unsaid), None);
    }

    fn ebml(id: &[u8], payload: &[u8]) -> Vec<u8> {
        let size = 0x4000 | u16::try_from(payload.len()).unwrap();
        [id, &size.to_be_bytes(), payload].concat()
    }

    #[test]
    fn a_webm_says_its_length_in_its_segment_info() {
        let head = ebml(&[0x1A, 0x45, 0xDF, 0xA3], &[]);
        let duration = ebml(&[0x44, 0x89], &2_500.0f64.to_be_bytes());
        let info = ebml(&[0x15, 0x49, 0xA9, 0x66], &duration);
        let segment = ebml(&[0x18, 0x53, 0x80, 0x67], &info);
        assert_eq!(video_seconds(&[&head[..], &segment].concat()), Some(2.5));

        // A live recording leaves the segment's size unknown, and may count
        // in another unit.
        let scale = ebml(&[0x2A, 0xD7, 0xB1], &[0x98, 0x96, 0x80]);
        let duration = ebml(&[0x44, 0x89], &300.0f32.to_be_bytes());
        let info = ebml(&[0x15, 0x49, 0xA9, 0x66], &[&scale[..], &duration].concat());
        let live = [&head[..], &[0x18, 0x53, 0x80, 0x67, 0xFF], &info].concat();
        assert_eq!(video_seconds(&live), Some(3.0));
    }

    #[test]
    fn an_avi_and_an_flv_say_theirs() {
        let mut avih = vec![0u8; 56];
        avih[..4].copy_from_slice(&40_000u32.to_le_bytes());
        avih[16..20].copy_from_slice(&250u32.to_le_bytes());
        let avi = [
            &b"RIFF\0\0\0\0AVI LIST\0\0\0\0hdrlavih\x38\0\0\0"[..],
            &avih,
        ]
        .concat();
        assert_eq!(video_seconds(&avi), Some(10.0));

        let flv = [
            &b"FLV\x01\x05\0\0\0\x09onMetaData\x08\0\0\0\x01\x00\x08duration\x00"[..],
            &61.5f64.to_be_bytes(),
        ]
        .concat();
        assert_eq!(video_seconds(&flv), Some(61.5));
    }

    /// Bytes that are no video, or a header cut short, have no length and
    /// never panic.
    #[test]
    fn a_length_that_is_not_there_is_unknown() {
        for bytes in [&b""[..], b"FLV", b"RIFF\0\0\0\0AVI ", b"not a video at all"] {
            assert_eq!(video_seconds(bytes), None, "{bytes:?}");
        }
        let whole = mp4_lasting(5);
        for end in 0..whole.len() {
            assert_eq!(video_seconds(&whole[..end]), None, "cut at {end}");
        }
        let webm = ebml(&[0x1A, 0x45, 0xDF, 0xA3], &[0; 4]);
        for end in 0..webm.len() {
            assert_eq!(video_seconds(&webm[..end]), None, "cut at {end}");
        }
        // A box that claims less than its own header would never end.
        assert_eq!(video_seconds(&[0, 0, 0, 4, b'f', b'r', b'e', b'e']), None);
    }
}
