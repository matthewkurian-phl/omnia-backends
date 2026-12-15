use std::fmt::Write as _;
use std::str::FromStr as _;

use anyhow::{Context as _, Result, anyhow, bail, ensure};
use chrono::{DateTime, NaiveDate, NaiveDateTime, NaiveTime, Utc};
use serde_json::{Number, Value as Json};
use tokio_postgres::types::{FromSql, Json as PgJson, Type};

// A column's value as the bytes the server sent, for the types tokio-postgres
// has no `FromSql` for.
pub struct Raw<'a>(pub &'a [u8]);

impl<'a> FromSql<'a> for Raw<'a> {
    fn from_sql(
        _ty: &Type, raw: &'a [u8],
    ) -> Result<Self, Box<dyn std::error::Error + Sync + Send>> {
        Ok(Self(raw))
    }

    fn accepts(_ty: &Type) -> bool {
        true
    }
}

// The hyphenated lowercase form Postgres prints.
pub fn uuid(raw: &[u8]) -> Result<String> {
    let bytes: &[u8; 16] = raw.try_into().context("a uuid is not 16 bytes")?;
    let mut text = String::with_capacity(36);
    for (index, byte) in bytes.iter().enumerate() {
        if matches!(index, 4 | 6 | 8 | 10) {
            text.push('-');
        }
        write!(text, "{byte:02x}")?;
    }
    Ok(text)
}

// The text Postgres prints, to the value's display scale, so `1.50` keeps its
// trailing zero. The digits are base 10,000, and `weight` is the power of the
// first.
pub fn numeric(raw: &[u8]) -> Result<String> {
    let mut wire = Wire(raw);
    let count = wire.u16()?;
    let weight = i32::from(wire.i16()?);
    let sign = wire.u16()?;
    let scale = usize::from(wire.u16()?);
    let mut digits = Vec::new();
    for _ in 0..count {
        let digit = wire.u16()?;
        ensure!(digit < 10_000, "a numeric digit is past 9999");
        digits.push(digit);
    }
    wire.end()?;

    let negative = match sign {
        0x0000 => false,
        0x4000 => true,
        0xC000 => return Ok("NaN".to_owned()),
        0xD000 => return Ok("Infinity".to_owned()),
        0xF000 => return Ok("-Infinity".to_owned()),
        _ => bail!("a numeric has sign {sign:#06x}"),
    };
    let digit = |index: i32| {
        usize::try_from(index).ok().and_then(|index| digits.get(index)).copied().unwrap_or(0)
    };

    // integer part
    let mut text = String::new();
    if negative {
        text.push('-');
    }
    if weight < 0 {
        text.push('0');
    } else {
        write!(text, "{}", digit(0))?;
        for index in 1..=weight {
            write!(text, "{:04}", digit(index))?;
        }
    }

    // fraction, cut to the display scale
    if scale > 0 {
        text.push('.');
        let start = text.len();
        let mut index = weight + 1;
        while text.len() - start < scale {
            write!(text, "{:04}", digit(index))?;
            index += 1;
        }
        text.truncate(start + scale);
    }
    Ok(text)
}

// pgvector's text form, `[0.12,-0.04]`.
pub fn vector(raw: &[u8]) -> Result<String> {
    let mut wire = Wire(raw);
    let dimensions = wire.u16()?;
    wire.u16()?;
    let mut text = String::from("[");
    for index in 0..dimensions {
        if index > 0 {
            text.push(',');
        }
        write!(text, "{}", wire.f32()?)?;
    }
    wire.end()?;
    text.push(']');
    Ok(text)
}

// Whether an array of `element` reads as JSON.
pub fn maps_element(element: &Type) -> bool {
    matches!(
        element.name(),
        "bool"
            | "int2"
            | "int4"
            | "int8"
            | "oid"
            | "float4"
            | "float8"
            | "text"
            | "varchar"
            | "name"
            | "uuid"
            | "numeric"
            | "json"
            | "jsonb"
            | "date"
            | "time"
            | "timestamp"
            | "timestamptz"
    )
}

// An array as JSON text, a dimension to a nesting level. Lower bounds are
// dropped. An element reads as its column would, with `json` and `jsonb`
// nested as JSON.
pub fn array(element: &Type, raw: &[u8]) -> Result<String> {
    let mut wire = Wire(raw);
    let dimensions = wire.i32()?;
    wire.i32()?;
    wire.u32()?;
    let mut lengths = Vec::new();
    for _ in 0..dimensions {
        let length = wire.i32()?;
        wire.i32()?;
        lengths.push(usize::try_from(length).context("an array dimension has a negative length")?);
    }
    let json = if lengths.is_empty() {
        Json::Array(Vec::new())
    } else {
        dimension(element, &lengths, &mut wire)?
    };
    wire.end()?;
    Ok(json.to_string())
}

fn dimension(element: &Type, lengths: &[usize], wire: &mut Wire<'_>) -> Result<Json> {
    let Some((&length, inner)) = lengths.split_first() else {
        return item(element, wire.item()?);
    };
    let mut items = Vec::new();
    for _ in 0..length {
        items.push(dimension(element, inner, wire)?);
    }
    Ok(Json::Array(items))
}

fn item(element: &Type, raw: Option<&[u8]>) -> Result<Json> {
    let Some(raw) = raw else {
        return Ok(Json::Null);
    };
    let json = match element.name() {
        "bool" => Json::Bool(decode(element, raw)?),
        "int2" => decode::<i16>(element, raw)?.into(),
        "int4" => decode::<i32>(element, raw)?.into(),
        "int8" => decode::<i64>(element, raw)?.into(),
        "oid" => decode::<u32>(element, raw)?.into(),
        "float4" => float(f64::from_str(&decode::<f32>(element, raw)?.to_string())?),
        "float8" => float(decode(element, raw)?),
        "text" | "varchar" | "name" => Json::String(decode(element, raw)?),
        "uuid" => Json::String(uuid(raw)?),
        "numeric" => Json::String(numeric(raw)?),
        "json" | "jsonb" => decode::<PgJson<Json>>(element, raw)?.0,
        "date" => Json::String(decode::<NaiveDate>(element, raw)?.to_string()),
        "time" => Json::String(decode::<NaiveTime>(element, raw)?.to_string()),
        "timestamp" => Json::String(decode::<NaiveDateTime>(element, raw)?.to_string()),
        "timestamptz" => Json::String(decode::<DateTime<Utc>>(element, raw)?.to_rfc3339()),
        other => bail!("an array of `{other}` is not mapped"),
    };
    Ok(json)
}

fn decode<'a, T: FromSql<'a>>(ty: &Type, raw: &'a [u8]) -> Result<T> {
    T::from_sql(ty, raw).map_err(|err| anyhow!(err))
}

// JSON has no `NaN` or infinity, so those read as the text Postgres prints.
fn float(value: f64) -> Json {
    Number::from_f64(value).map_or_else(
        || {
            let text = if value.is_nan() {
                "NaN"
            } else if value > 0.0 {
                "Infinity"
            } else {
                "-Infinity"
            };
            Json::String(text.to_owned())
        },
        Json::Number,
    )
}

// The big-endian fields of a value's binary form, read front to back.
struct Wire<'a>(&'a [u8]);

impl<'a> Wire<'a> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N]> {
        let (head, rest) = self.0.split_first_chunk::<N>().context("the value ends early")?;
        self.0 = rest;
        Ok(*head)
    }

    fn u16(&mut self) -> Result<u16> {
        self.take().map(u16::from_be_bytes)
    }

    fn i16(&mut self) -> Result<i16> {
        self.take().map(i16::from_be_bytes)
    }

    fn i32(&mut self) -> Result<i32> {
        self.take().map(i32::from_be_bytes)
    }

    fn u32(&mut self) -> Result<u32> {
        self.take().map(u32::from_be_bytes)
    }

    fn f32(&mut self) -> Result<f32> {
        self.take().map(f32::from_be_bytes)
    }

    // An array element: its length, `-1` for `NULL`, then its bytes.
    fn item(&mut self) -> Result<Option<&'a [u8]>> {
        let Ok(length) = usize::try_from(self.i32()?) else {
            return Ok(None);
        };
        ensure!(length <= self.0.len(), "the value ends early");
        let (item, rest) = self.0.split_at(length);
        self.0 = rest;
        Ok(Some(item))
    }

    fn end(&self) -> Result<()> {
        ensure!(self.0.is_empty(), "the value runs past its content");
        Ok(())
    }
}
