//! Zero-dependency RFC 6455 WebSocket framing + gRPC 5-byte length-prefixed framing.

use std::io::{self, Read};

/// RFC 6455 Section 1.3 globally unique identifier for handshake accept keys.
const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

/// Maximum WebSocket frame payload accepted from a client (16 MiB).
const MAX_WS_PAYLOAD: usize = 16 * 1024 * 1024;

/// WebSocket frame opcodes supported by AgenticDB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum WsOpcode {
    Text = 0x1,
    Binary = 0x2,
    Close = 0x8,
    Ping = 0x9,
    Pong = 0xA,
}

impl WsOpcode {
    fn from_u8(byte: u8) -> Option<Self> {
        match byte & 0x0F {
            0x1 => Some(Self::Text),
            0x2 => Some(Self::Binary),
            0x8 => Some(Self::Close),
            0x9 => Some(Self::Ping),
            0xA => Some(Self::Pong),
            _ => None,
        }
    }
}

/// Decoded WebSocket frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WsFrame {
    pub fin: bool,
    pub opcode: WsOpcode,
    pub payload: Vec<u8>,
}

/// Computes the `Sec-WebSocket-Accept` header value per RFC 6455 Section 1.3.
#[must_use]
pub fn websocket_accept_key(client_key: &str) -> String {
    let mut input = Vec::with_capacity(client_key.len() + WS_GUID.len());
    input.extend_from_slice(client_key.trim().as_bytes());
    input.extend_from_slice(WS_GUID.as_bytes());
    let digest = sha1(&input);
    base64_encode(&digest)
}

/// Encodes an unmasked server-to-client WebSocket frame (FIN=1).
#[must_use]
pub fn encode_ws_frame(opcode: WsOpcode, payload: &[u8]) -> Vec<u8> {
    let len = payload.len();
    let header_len = if len < 126 {
        2
    } else if len <= u16::MAX as usize {
        4
    } else {
        10
    };
    let mut out = Vec::with_capacity(header_len + len);
    out.push(0x80 | (opcode as u8));
    if len < 126 {
        out.push(len as u8);
    } else if len <= u16::MAX as usize {
        out.push(126);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(127);
        out.extend_from_slice(&(len as u64).to_be_bytes());
    }
    out.extend_from_slice(payload);
    out
}

/// Encodes a UTF-8 text WebSocket frame.
#[must_use]
pub fn encode_ws_text(text: &str) -> Vec<u8> {
    encode_ws_frame(WsOpcode::Text, text.as_bytes())
}

/// Encodes a WebSocket close frame with a 16-bit status code and UTF-8 reason.
#[must_use]
pub fn encode_ws_close(code: u16, reason: &str) -> Vec<u8> {
    let mut payload = Vec::with_capacity(2 + reason.len());
    payload.extend_from_slice(&code.to_be_bytes());
    payload.extend_from_slice(reason.as_bytes());
    encode_ws_frame(WsOpcode::Close, &payload)
}

/// Decodes a single WebSocket frame from `reader`, unmasking if the MASK bit is set.
pub fn decode_ws_frame(reader: &mut impl Read) -> io::Result<WsFrame> {
    let mut header = [0u8; 2];
    reader.read_exact(&mut header)?;
    let fin = (header[0] & 0x80) != 0;
    let opcode = WsOpcode::from_u8(header[0]).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported websocket opcode: 0x{:x}", header[0] & 0x0F),
        )
    })?;
    let masked = (header[1] & 0x80) != 0;
    let len_code = header[1] & 0x7F;
    let payload_len = match len_code {
        0..=125 => usize::from(len_code),
        126 => {
            let mut ext = [0u8; 2];
            reader.read_exact(&mut ext)?;
            usize::from(u16::from_be_bytes(ext))
        }
        127 => {
            let mut ext = [0u8; 8];
            reader.read_exact(&mut ext)?;
            let raw = u64::from_be_bytes(ext);
            usize::try_from(raw).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "websocket length overflow")
            })?
        }
        _ => unreachable!(),
    };
    if payload_len > MAX_WS_PAYLOAD {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "websocket payload exceeds 16 MiB limit",
        ));
    }
    let mask = if masked {
        let mut key = [0u8; 4];
        reader.read_exact(&mut key)?;
        Some(key)
    } else {
        None
    };
    let mut payload = vec![0u8; payload_len];
    reader.read_exact(&mut payload)?;
    if let Some(key) = mask {
        for (idx, byte) in payload.iter_mut().enumerate() {
            *byte ^= key[idx & 3];
        }
    }
    Ok(WsFrame {
        fin,
        opcode,
        payload,
    })
}

/// Encodes a gRPC 5-byte length-prefixed message frame:
/// `[compressed: 1 byte][length: 4 bytes big-endian][payload]`.
#[must_use]
pub fn encode_grpc_frame(compressed: bool, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(5 + payload.len());
    out.push(u8::from(compressed));
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(payload);
    out
}

/// Decodes a single gRPC 5-byte length-prefixed message frame.
pub fn decode_grpc_frame(bytes: &[u8]) -> Result<(bool, &[u8]), &'static str> {
    if bytes.len() < 5 {
        return Err("grpc frame shorter than 5-byte header");
    }
    let compressed = match bytes[0] {
        0 => false,
        1 => true,
        _ => return Err("invalid grpc compression flag"),
    };
    let len = u32::from_be_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]) as usize;
    if bytes.len() < 5 + len {
        return Err("truncated grpc frame payload");
    }
    Ok((compressed, &bytes[5..5 + len]))
}

/// Pure-Rust FIPS 180-4 SHA-1 used exclusively for the RFC 6455 WebSocket handshake.
fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h0: u32 = 0x6745_2301;
    let mut h1: u32 = 0xEFCD_AB89;
    let mut h2: u32 = 0x98BA_DCFE;
    let mut h3: u32 = 0x1032_5476;
    let mut h4: u32 = 0xC3D2_E1F0;

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 80];
    for chunk in padded.as_chunks::<64>().0 {
        for (i, word) in w.iter_mut().take(16).enumerate() {
            let offset = i * 4;
            *word = u32::from_be_bytes([
                chunk[offset],
                chunk[offset + 1],
                chunk[offset + 2],
                chunk[offset + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }

        let mut a = h0;
        let mut b = h1;
        let mut c = h2;
        let mut d = h3;
        let mut e = h4;

        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC_u32),
                _ => (b ^ c ^ d, 0xCA62_C1D6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }

        h0 = h0.wrapping_add(a);
        h1 = h1.wrapping_add(b);
        h2 = h2.wrapping_add(c);
        h3 = h3.wrapping_add(d);
        h4 = h4.wrapping_add(e);
    }

    let mut out = [0u8; 20];
    out[0..4].copy_from_slice(&h0.to_be_bytes());
    out[4..8].copy_from_slice(&h1.to_be_bytes());
    out[8..12].copy_from_slice(&h2.to_be_bytes());
    out[12..16].copy_from_slice(&h3.to_be_bytes());
    out[16..20].copy_from_slice(&h4.to_be_bytes());
    out
}

/// Standard RFC 4648 Base64 encoder.
fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn rfc6455_handshake_accept_key_matches_spec_vector() {
        assert_eq!(
            websocket_accept_key("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }

    #[test]
    fn ws_frame_roundtrip_small_medium_and_masked() {
        let encoded = encode_ws_text("hello cdc");
        let decoded = decode_ws_frame(&mut Cursor::new(encoded)).unwrap();
        assert!(decoded.fin);
        assert_eq!(decoded.opcode, WsOpcode::Text);
        assert_eq!(decoded.payload, b"hello cdc");

        let big = vec![b'x'; 512];
        let encoded_big = encode_ws_frame(WsOpcode::Binary, &big);
        let decoded_big = decode_ws_frame(&mut Cursor::new(encoded_big)).unwrap();
        assert_eq!(decoded_big.payload, big);

        // Masked client frame ("Hi")
        let mask = [0x37u8, 0xFA, 0x21, 0x3D];
        let mut masked_frame = vec![0x81, 0x80 | 2];
        masked_frame.extend_from_slice(&mask);
        masked_frame.push(b'H' ^ mask[0]);
        masked_frame.push(b'i' ^ mask[1]);
        let decoded_masked = decode_ws_frame(&mut Cursor::new(masked_frame)).unwrap();
        assert_eq!(decoded_masked.opcode, WsOpcode::Text);
        assert_eq!(decoded_masked.payload, b"Hi");
    }

    #[test]
    fn grpc_frame_roundtrip_and_validation() {
        let frame = encode_grpc_frame(false, b"{\"ok\":true}");
        let (compressed, payload) = decode_grpc_frame(&frame).unwrap();
        assert!(!compressed);
        assert_eq!(payload, b"{\"ok\":true}");
        assert!(decode_grpc_frame(&[0, 0, 0]).is_err());
        assert!(decode_grpc_frame(&[2, 0, 0, 0, 0]).is_err());
        assert!(decode_grpc_frame(&[0, 0, 0, 0, 9, 1, 2]).is_err());
    }
}
