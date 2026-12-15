use std::error::Error;
use std::fmt;

use anyhow::{Context as _, anyhow, bail};
use chrono::{DateTime, NaiveDate, NaiveDateTime, NaiveTime, Utc};
use tokio_postgres::types::private::BytesMut;
use tokio_postgres::types::{Format, IsNull, Json, Kind, ToSql, Type, to_sql_checked};

pub type ParamRef<'a> = &'a (dyn ToSql + Sync);

// An `omnia:sql` `Value` as a `ToSql` parameter.
#[derive(PartialEq)]
pub enum PgType {
    Int32(Option<i32>),
    Int64(Option<i64>),
    Uint32(Option<u32>),
    Float(Option<f32>),
    Double(Option<f64>),
    Text(Option<String>),
    Bool(Option<bool>),
    Date(Option<NaiveDate>),
    Time(Option<NaiveTime>),
    Timestamp(Option<NaiveDateTime>),
    TimestampTz(Option<DateTime<Utc>>),
    Binary(Option<Vec<u8>>),
    // A value in Postgres's text format, which the server parses as the
    // parameter's type. It is never `NULL`.
    Literal(String),
}

impl PgType {
    // This value converted to `ty` when `ty` holds it exactly, or unchanged
    // when it is `NULL` or already that type.
    pub(crate) fn convert(self, ty: &Type) -> anyhow::Result<Self> {
        if self.is_null() || self.encodes_as(ty) {
            return Ok(self);
        }
        let label = self.label();
        let name = ty.name();
        self.converted(ty)?.ok_or_else(|| anyhow!("{label} does not convert to {name}"))
    }

    const fn is_null(&self) -> bool {
        matches!(
            self,
            Self::Int32(None)
                | Self::Int64(None)
                | Self::Uint32(None)
                | Self::Float(None)
                | Self::Double(None)
                | Self::Text(None)
                | Self::Bool(None)
                | Self::Date(None)
                | Self::Time(None)
                | Self::Timestamp(None)
                | Self::TimestampTz(None)
                | Self::Binary(None)
        )
    }

    fn encodes_as(&self, ty: &Type) -> bool {
        match self {
            Self::Int32(_) => <i32 as ToSql>::accepts(ty),
            Self::Int64(_) => <i64 as ToSql>::accepts(ty),
            Self::Uint32(_) => <u32 as ToSql>::accepts(ty),
            Self::Float(_) => <f32 as ToSql>::accepts(ty),
            Self::Double(_) => <f64 as ToSql>::accepts(ty),
            Self::Text(_) => <String as ToSql>::accepts(ty),
            Self::Bool(_) => <bool as ToSql>::accepts(ty),
            Self::Date(_) => <NaiveDate as ToSql>::accepts(ty),
            Self::Time(_) => <NaiveTime as ToSql>::accepts(ty),
            Self::Timestamp(_) => <NaiveDateTime as ToSql>::accepts(ty),
            Self::TimestampTz(_) => <DateTime<Utc> as ToSql>::accepts(ty),
            Self::Binary(_) => <Vec<u8> as ToSql>::accepts(ty),
            Self::Literal(_) => true,
        }
    }

    fn converted(self, ty: &Type) -> anyhow::Result<Option<Self>> {
        if let Some(number) = Number::from_value(&self) {
            return Ok(number.cast(ty));
        }
        match self {
            Self::Text(Some(text)) if <Vec<u8> as ToSql>::accepts(ty) => {
                Ok(Some(Self::Binary(Some(text.into_bytes()))))
            }
            Self::Text(Some(text)) if parses_text(ty) => Ok(Some(Self::Literal(text))),
            Self::Text(Some(text)) if matches!(ty.kind(), Kind::Array(_)) => {
                Ok(Some(Self::Literal(array_literal(&text, ty)?)))
            }
            Self::Text(Some(text)) if <Json<serde_json::Value> as ToSql>::accepts(ty) => {
                serde_json::from_str::<serde_json::Value>(&text).context("text is not json")?;
                Ok(Some(Self::Text(Some(text))))
            }
            Self::Binary(Some(bytes)) if <String as ToSql>::accepts(ty) => {
                let text = String::from_utf8(bytes).context("binary is not valid UTF-8")?;
                Ok(Some(Self::Text(Some(text))))
            }
            Self::Timestamp(Some(naive)) if <DateTime<Utc> as ToSql>::accepts(ty) => {
                Ok(Some(Self::TimestampTz(Some(naive.and_utc()))))
            }
            Self::TimestampTz(Some(instant)) if <NaiveDateTime as ToSql>::accepts(ty) => {
                Ok(Some(Self::Timestamp(Some(instant.naive_utc()))))
            }
            _ => Ok(None),
        }
    }

    const fn label(&self) -> &'static str {
        match self {
            Self::Int32(_) => "an int32",
            Self::Int64(_) => "an int64",
            Self::Uint32(_) => "a uint32",
            Self::Float(_) => "a float32",
            Self::Double(_) => "a float64",
            Self::Text(_) | Self::Literal(_) => "text",
            Self::Bool(_) => "a boolean",
            Self::Date(_) => "a date",
            Self::Time(_) => "a time",
            Self::Timestamp(_) => "a timestamp",
            Self::TimestampTz(_) => "a timestamp with a time zone",
            Self::Binary(_) => "binary",
        }
    }
}

// A value prints as its type alone: tokio-postgres logs each parameter's
// `Debug`, and a value may be a secret.
impl fmt::Debug for PgType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Int32(_) => "Int32",
            Self::Int64(_) => "Int64",
            Self::Uint32(_) => "Uint32",
            Self::Float(_) => "Float",
            Self::Double(_) => "Double",
            Self::Text(_) => "Text",
            Self::Bool(_) => "Bool",
            Self::Date(_) => "Date",
            Self::Time(_) => "Time",
            Self::Timestamp(_) => "Timestamp",
            Self::TimestampTz(_) => "TimestampTz",
            Self::Binary(_) => "Binary",
            Self::Literal(_) => "Literal",
        };
        let mut tuple = f.debug_tuple(name);
        if self.is_null() {
            tuple.field(&None::<()>).finish()
        } else {
            tuple.finish_non_exhaustive()
        }
    }
}

impl ToSql for PgType {
    to_sql_checked!();

    fn to_sql(
        &self, ty: &Type, out: &mut BytesMut,
    ) -> Result<IsNull, Box<dyn Error + Send + Sync>> {
        match self {
            Self::Int32(value) => write_optional(value.as_ref(), ty, out),
            Self::Int64(value) => write_optional(value.as_ref(), ty, out),
            Self::Uint32(value) => write_optional(value.as_ref(), ty, out),
            Self::Float(value) => write_optional(value.as_ref(), ty, out),
            Self::Double(value) => write_optional(value.as_ref(), ty, out),
            Self::Text(value) => match value.as_ref() {
                Some(raw) if <Json<serde_json::Value> as ToSql>::accepts(ty) => {
                    let parsed: serde_json::Value = serde_json::from_str(raw)?;
                    Json(parsed).to_sql_checked(ty, out)
                }
                value => write_optional(value, ty, out),
            },
            Self::Bool(value) => write_optional(value.as_ref(), ty, out),
            Self::Date(value) => write_optional(value.as_ref(), ty, out),
            Self::Time(value) => write_optional(value.as_ref(), ty, out),
            Self::Timestamp(value) => write_optional(value.as_ref(), ty, out),
            Self::TimestampTz(value) => write_optional(value.as_ref(), ty, out),
            Self::Binary(value) => write_optional(value.as_ref(), ty, out),
            Self::Literal(text) => {
                out.extend_from_slice(text.as_bytes());
                Ok(IsNull::No)
            }
        }
    }

    fn accepts(ty: &Type) -> bool {
        <i32 as ToSql>::accepts(ty)
            || <i64 as ToSql>::accepts(ty)
            || <u32 as ToSql>::accepts(ty)
            || <f32 as ToSql>::accepts(ty)
            || <f64 as ToSql>::accepts(ty)
            || <String as ToSql>::accepts(ty)
            || <Json<serde_json::Value> as ToSql>::accepts(ty)
            || <bool as ToSql>::accepts(ty)
            || <NaiveDate as ToSql>::accepts(ty)
            || <NaiveTime as ToSql>::accepts(ty)
            || <NaiveDateTime as ToSql>::accepts(ty)
            || <DateTime<Utc> as ToSql>::accepts(ty)
            || <Vec<u8> as ToSql>::accepts(ty)
            || parses_text(ty)
            || matches!(ty.kind(), Kind::Array(_))
    }

    fn encode_format(&self, _ty: &Type) -> Format {
        match self {
            Self::Literal(_) => Format::Text,
            _ => Format::Binary,
        }
    }
}

// The types text binds to as written, for the server to parse.
fn parses_text(ty: &Type) -> bool {
    *ty == Type::UUID || *ty == Type::NUMERIC || ty.name() == "vector"
}

// A JSON array as a Postgres array literal, a nesting level to a dimension.
// Every element is quoted, which each type's input accepts. Into an array of
// `json` or `jsonb`, an element is the JSON it holds, nested arrays included.
fn array_literal(text: &str, ty: &Type) -> anyhow::Result<String> {
    let parsed: serde_json::Value =
        serde_json::from_str(text).context("text is not a JSON array")?;
    let serde_json::Value::Array(items) = parsed else {
        bail!("text is not a JSON array");
    };
    let holds_json = match ty.kind() {
        Kind::Array(element) => <Json<serde_json::Value> as ToSql>::accepts(element),
        _ => false,
    };
    let mut literal = String::new();
    write_array(&items, holds_json, &mut literal);
    Ok(literal)
}

fn write_array(items: &[serde_json::Value], holds_json: bool, out: &mut String) {
    out.push('{');
    for (index, item) in items.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        match item {
            serde_json::Value::Null => out.push_str("NULL"),
            serde_json::Value::Array(inner) if !holds_json => write_array(inner, holds_json, out),
            serde_json::Value::String(text) if !holds_json => quote(text, out),
            other => quote(&other.to_string(), out),
        }
    }
    out.push('}');
}

fn quote(text: &str, out: &mut String) {
    out.push('"');
    for char in text.chars() {
        if matches!(char, '"' | '\\') {
            out.push('\\');
        }
        out.push(char);
    }
    out.push('"');
}

// `NULL` is written before the inner type checks the parameter, so a `NULL`
// binds even when its case is not the parameter's type.
fn write_optional<T>(
    value: Option<&T>, ty: &Type, out: &mut BytesMut,
) -> Result<IsNull, Box<dyn Error + Send + Sync>>
where
    T: ToSql + Sync,
{
    value.map_or_else(|| Ok(IsNull::Yes), |inner| inner.to_sql_checked(ty, out))
}

#[derive(Clone, Copy)]
enum Number {
    I32(i32),
    I64(i64),
    U32(u32),
    F32(f32),
    F64(f64),
}

impl Number {
    const fn from_value(value: &PgType) -> Option<Self> {
        Some(match value {
            PgType::Int32(Some(n)) => Self::I32(*n),
            PgType::Int64(Some(n)) => Self::I64(*n),
            PgType::Uint32(Some(n)) => Self::U32(*n),
            PgType::Float(Some(n)) => Self::F32(*n),
            PgType::Double(Some(n)) => Self::F64(*n),
            _ => return None,
        })
    }

    fn cast(self, ty: &Type) -> Option<PgType> {
        if <i32 as ToSql>::accepts(ty) {
            return Some(PgType::Int32(Some(self.to_i32()?)));
        }
        if <i64 as ToSql>::accepts(ty) {
            return Some(PgType::Int64(Some(self.to_i64()?)));
        }
        if <u32 as ToSql>::accepts(ty) {
            return Some(PgType::Uint32(Some(self.to_u32()?)));
        }
        if <f32 as ToSql>::accepts(ty) {
            return Some(PgType::Float(Some(self.to_f32()?)));
        }
        if <f64 as ToSql>::accepts(ty) {
            return Some(PgType::Double(Some(self.to_f64()?)));
        }
        if *ty == Type::NUMERIC {
            return Some(PgType::Literal(self.to_decimal()));
        }
        None
    }

    // The decimal a float prints as is the shortest that reads back as it, so
    // `0.1_f32` is `0.1`.
    fn to_decimal(self) -> String {
        match self {
            Self::I32(value) => value.to_string(),
            Self::I64(value) => value.to_string(),
            Self::U32(value) => value.to_string(),
            Self::F32(value) if value.is_finite() => value.to_string(),
            Self::F64(value) if value.is_finite() => value.to_string(),
            Self::F32(value) => non_finite(f64::from(value)),
            Self::F64(value) => non_finite(value),
        }
    }

    fn to_i32(self) -> Option<i32> {
        i32::try_from(self.to_i64()?).ok()
    }

    fn to_u32(self) -> Option<u32> {
        u32::try_from(self.to_i64()?).ok()
    }

    fn to_i64(self) -> Option<i64> {
        match self {
            Self::I32(value) => Some(i64::from(value)),
            Self::I64(value) => Some(value),
            Self::U32(value) => Some(i64::from(value)),
            Self::F32(value) => float_to_i64(f64::from(value)),
            Self::F64(value) => float_to_i64(value),
        }
    }

    fn to_f64(self) -> Option<f64> {
        match self {
            Self::I32(value) => Some(f64::from(value)),
            Self::U32(value) => Some(f64::from(value)),
            Self::I64(value) => i64_to_f64(value),
            Self::F32(value) => Some(f64::from(value)),
            Self::F64(value) => Some(value),
        }
    }

    fn to_f32(self) -> Option<f32> {
        f64_to_f32(self.to_f64()?)
    }
}

fn non_finite(value: f64) -> String {
    let text = if value.is_nan() {
        "NaN"
    } else if value > 0.0 {
        "Infinity"
    } else {
        "-Infinity"
    };
    text.to_owned()
}

// Casting back saturates, so `i64::MAX as f64 as i64` is `i64::MAX` though the
// float is 2^63. A float at or above that value is not the integer.
fn i64_to_f64(value: i64) -> Option<f64> {
    #[expect(clippy::cast_precision_loss, reason = "rejected unless the float is that integer")]
    let float = value as f64;
    #[expect(clippy::cast_precision_loss, reason = "i64::MAX rounds to 2^63, which is not an i64")]
    if float >= i64::MAX as f64 {
        return None;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the range check keeps the float inside i64"
    )]
    let back = float as i64;
    (back == value).then_some(float)
}

// A float outside `i64` saturates when cast, so the range is checked before
// the value is required to round-trip.
fn float_to_i64(value: f64) -> Option<i64> {
    if !value.is_finite() {
        return None;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "i64::MAX rounds to 2^63, the first saturating value"
    )]
    let max = i64::MAX as f64;
    #[expect(clippy::cast_precision_loss, reason = "i64::MIN is exactly -2^63")]
    let min = i64::MIN as f64;
    if value >= max || value < min {
        return None;
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the range check keeps the float inside i64"
    )]
    let int = value as i64;
    #[expect(clippy::cast_precision_loss, reason = "rejected unless the integer is that float")]
    #[expect(clippy::float_cmp, reason = "exact means the same value, not a tolerance")]
    (int as f64 == value).then_some(int)
}

// Infinity is the same value in both widths. A finite value that overflows is
// not, and neither is `NaN`, which the equality rejects.
fn f64_to_f32(value: f64) -> Option<f32> {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "rejected unless the narrower value matches"
    )]
    let narrow = value as f32;
    #[expect(clippy::float_cmp, reason = "exact means the same value, not a tolerance")]
    (f64::from(narrow) == value).then_some(narrow)
}

// The exactness rules and the pairings kept across types. The live suite
// proves a server accepts what converts.
#[cfg(test)]
mod tests {
    use chrono::NaiveDate;

    use super::{PgType, Type};

    #[test]
    fn numeric_boundaries() {
        assert_eq!(PgType::Int32(Some(7)).convert(&Type::INT8).unwrap(), PgType::Int64(Some(7)));
        assert_eq!(PgType::Int64(Some(42)).convert(&Type::INT4).unwrap(), PgType::Int32(Some(42)));
        assert_eq!(
            PgType::Int32(Some(i32::MAX)).convert(&Type::FLOAT8).unwrap(),
            PgType::Double(Some(f64::from(i32::MAX)))
        );
        assert_eq!(
            PgType::Int64(Some(1_i64 << 53)).convert(&Type::FLOAT8).unwrap(),
            PgType::Double(Some(9_007_199_254_740_992.0))
        );
        assert_eq!(
            PgType::Int64(Some(i64::MIN)).convert(&Type::FLOAT8).unwrap(),
            PgType::Double(Some(-9_223_372_036_854_775_808.0))
        );
        assert_eq!(
            PgType::Float(Some(0.5)).convert(&Type::FLOAT8).unwrap(),
            PgType::Double(Some(0.5))
        );
        assert_eq!(
            PgType::Double(Some(0.25)).convert(&Type::FLOAT4).unwrap(),
            PgType::Float(Some(0.25))
        );
        assert_eq!(
            PgType::Float(Some(f32::INFINITY)).convert(&Type::FLOAT8).unwrap(),
            PgType::Double(Some(f64::INFINITY))
        );
        assert_eq!(
            PgType::Double(Some(f64::INFINITY)).convert(&Type::FLOAT4).unwrap(),
            PgType::Float(Some(f32::INFINITY))
        );
        assert_eq!(
            PgType::Double(Some(f64::NEG_INFINITY)).convert(&Type::FLOAT4).unwrap(),
            PgType::Float(Some(f32::NEG_INFINITY))
        );
        assert_eq!(PgType::Double(Some(3.0)).convert(&Type::INT8).unwrap(), PgType::Int64(Some(3)));
        assert_eq!(
            PgType::Int64(Some(10)).convert(&Type::FLOAT8).unwrap(),
            PgType::Double(Some(10.0))
        );

        let refused = [
            (PgType::Int64(Some(3_000_000_000)), &Type::INT4, "an int64 does not convert to int4"),
            (PgType::Double(Some(1.5)), &Type::INT8, "a float64 does not convert to int8"),
            (
                PgType::Int64(Some((1_i64 << 53) + 1)),
                &Type::FLOAT8,
                "an int64 does not convert to float8",
            ),
            (PgType::Int64(Some(i64::MAX)), &Type::FLOAT8, "an int64 does not convert to float8"),
            (PgType::Int32(Some(i32::MAX)), &Type::FLOAT4, "an int32 does not convert to float4"),
            (PgType::Double(Some(0.1)), &Type::FLOAT4, "a float64 does not convert to float4"),
            (PgType::Double(Some(1e39)), &Type::FLOAT4, "a float64 does not convert to float4"),
            (PgType::Double(Some(f64::NAN)), &Type::FLOAT4, "a float64 does not convert to float4"),
        ];
        for (value, ty, message) in refused {
            let err = value.convert(ty).expect_err(message);
            assert_eq!(err.to_string(), message);
        }
    }

    #[test]
    fn kept_pairings() {
        assert_eq!(PgType::Text(None).convert(&Type::INT8).unwrap(), PgType::Text(None));
        assert_eq!(
            PgType::Text(Some("héllo".to_owned())).convert(&Type::BYTEA).unwrap(),
            PgType::Binary(Some("héllo".as_bytes().to_vec()))
        );
        assert_eq!(
            PgType::Binary(Some("héllo".as_bytes().to_vec())).convert(&Type::TEXT).unwrap(),
            PgType::Text(Some("héllo".to_owned()))
        );
        let json = r#"{"a":1}"#;
        assert_eq!(
            PgType::Text(Some(json.to_owned())).convert(&Type::JSONB).unwrap(),
            PgType::Text(Some(json.to_owned()))
        );

        let naive = NaiveDate::from_ymd_opt(2024, 1, 20).unwrap().and_hms_opt(15, 30, 45).unwrap();
        assert_eq!(
            PgType::Timestamp(Some(naive)).convert(&Type::TIMESTAMPTZ).unwrap(),
            PgType::TimestampTz(Some(naive.and_utc()))
        );
        let instant = naive.and_utc();
        assert_eq!(
            PgType::TimestampTz(Some(instant)).convert(&Type::TIMESTAMP).unwrap(),
            PgType::Timestamp(Some(instant.naive_utc()))
        );
    }

    #[test]
    fn text_literals() {
        let literal = |text: &str| PgType::Literal(text.to_owned());
        let text = |text: &str| PgType::Text(Some(text.to_owned()));

        let uuid = "A0EEBC99-9C0B-4EF8-BB6D-6BB9BD380A11";
        assert_eq!(text(uuid).convert(&Type::UUID).unwrap(), literal(uuid));
        assert_eq!(text("12.50").convert(&Type::NUMERIC).unwrap(), literal("12.50"));
        assert_eq!(
            PgType::Int64(Some(i64::MAX)).convert(&Type::NUMERIC).unwrap(),
            literal("9223372036854775807")
        );
        assert_eq!(PgType::Float(Some(0.1)).convert(&Type::NUMERIC).unwrap(), literal("0.1"));
        assert_eq!(PgType::Double(Some(-2.5)).convert(&Type::NUMERIC).unwrap(), literal("-2.5"));
        assert_eq!(
            PgType::Double(Some(f64::NEG_INFINITY)).convert(&Type::NUMERIC).unwrap(),
            literal("-Infinity")
        );
        assert_eq!(PgType::Text(None).convert(&Type::UUID).unwrap(), PgType::Text(None));

        assert_eq!(
            text(r#"["a","b \"c\" \\d",null,"NULL"]"#).convert(&Type::TEXT_ARRAY).unwrap(),
            literal(r#"{"a","b \"c\" \\d",NULL,"NULL"}"#)
        );
        assert_eq!(
            text("[[1,2],[3,null]]").convert(&Type::INT8_ARRAY).unwrap(),
            literal(r#"{{"1","2"},{"3",NULL}}"#)
        );
        assert_eq!(text("[]").convert(&Type::INT4_ARRAY).unwrap(), literal("{}"));
        assert_eq!(
            text(r#"[{"a":[1]},[2],"x",null]"#).convert(&Type::JSONB_ARRAY).unwrap(),
            literal(r#"{"{\"a\":[1]}","[2]","\"x\"",NULL}"#)
        );

        for refused in [r#"{"a":1}"#, "[1,", "1"] {
            let err = text(refused).convert(&Type::TEXT_ARRAY).expect_err(refused);
            assert_eq!(err.to_string(), "text is not a JSON array", "{refused}");
        }
    }

    #[test]
    fn other_mismatches() {
        let err = PgType::Text(Some("12345678".to_owned()))
            .convert(&Type::INT8)
            .expect_err("text binds to int8");
        assert_eq!(err.to_string(), "text does not convert to int8");

        let err =
            PgType::Int32(Some(7)).convert(&Type::DATE).expect_err("an int32 binds to a date");
        assert_eq!(err.to_string(), "an int32 does not convert to date");

        let err = PgType::Binary(Some(vec![0xff]))
            .convert(&Type::TEXT)
            .expect_err("invalid utf-8 binds to text");
        assert!(err.to_string().contains("UTF-8"), "{err}");

        let err = PgType::Text(Some("not json".to_owned()))
            .convert(&Type::JSON)
            .expect_err("text that is not json binds");
        assert!(err.to_string().contains("json"), "{err}");
    }
}
