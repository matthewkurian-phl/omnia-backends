//! Live `omnia:sql` for the Postgres backend: the `omnia_test::contract::sql`
//! rows from a real guest, and the mappings, transactions, and pool
//! behaviour no guest row reaches.
//!
//! The round trips are the acceptance gate for the `into_param` /
//! `into_wasi_row` mapping pair, since only a real server proves it accepts
//! what `PgType` encodes. `batch_abandoned` is the transaction's gate: a
//! batch dropped part-way leaves nothing behind. `terminated_backend` is the
//! pool's gate: a session killed on the server is replaced at the next
//! checkout. `secret_params` is the logs' gate: no line carries a value a
//! statement binds. `sql_oversized` is the size limit's gate: a result past
//! the host's limit fails promptly, and the transaction it fails in rolls
//! back.
//!
//! `#[ignore]`d so it never touches the network in CI. The rows drop their
//! tables first, so run against a local database (`POSTGRES_URL`):
//! `cargo nextest run -p omnia-postgres --all-features --run-ignored all`.

#![cfg(not(target_arch = "wasm32"))]

mod support;

use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use omnia::{Connect as _, ExitStatus, FromEnv as _};
use omnia_postgres::{Client, ConnectOptions};
use omnia_test::host::{Backends, Deployment};
use omnia_wasi_sql::{
    Connection, Error, FutureResult, Limits, Row, SqlClient, Statement, Value, WasiSql,
};
use support::Captured;

// Every sql program in `crates/test-programs` must have a matching test
// here; a new program without one fails to compile.
test_programs::foreach_sql!();

async fn connect() -> Result<Arc<dyn Connection>> {
    Client::connect().await?.open("default".to_owned()).await
}

fn assert_field(row: &Row, name: &str, expected: &Value) {
    let field = row
        .fields
        .iter()
        .find(|f| f.name == name)
        .unwrap_or_else(|| panic!("column '{name}' missing from row"));
    assert_eq!(&field.value, expected, "column '{name}' round-trip");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "live: drops the rows' tables in a local Postgres (POSTGRES_URL); run with --run-ignored"]
async fn sql_sql_db() -> Result<()> {
    let client = Client::connect().await?;
    let conn = client.open("default".to_owned()).await?;
    for table in [
        "batch_items",
        "rollback_items",
        "conversion_items",
        "placeholder_items",
        "transaction_items",
        "value_items",
    ] {
        conn.execute(format!("DROP TABLE IF EXISTS {table}"), vec![]).await?;
    }
    drop(conn);
    let backends = Backends::defaults().await.sql(client);

    let status = Deployment::new()
        .guest("guest", test_programs::SQL_SQL_DB)
        .run_host::<WasiSql, _>(backends)
        .await?;
    assert_eq!(status, ExitStatus::SUCCESS, "guest failed");
    Ok(())
}

// Each of the guest's queries ends in a row that sleeps a minute, so a backend
// that reads past the limit, or a rollback behind a statement nothing
// cancelled, outlasts the bound.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "live: needs a reachable Postgres (POSTGRES_URL); run with --run-ignored"]
async fn sql_oversized() -> Result<()> {
    let backends = Backends::defaults().await.sql(Limited(Client::connect().await?));
    let deployment = Deployment::new().guest("guest", test_programs::SQL_OVERSIZED);
    let run = deployment.run_host::<WasiSql, _>(backends);

    let status = tokio::time::timeout(Duration::from_secs(15), run)
        .await
        .expect("the guest finishes within its bound")?;
    assert_eq!(status, ExitStatus::SUCCESS, "guest `oversized` failed");
    Ok(())
}

#[derive(Clone, Debug)]
struct Limited(Client);

impl SqlClient for Limited {
    fn open(&self, name: String) -> FutureResult<Arc<dyn Connection>> {
        self.0.open(name)
    }

    fn limits(&self) -> Limits {
        Limits { max_bytes: 4 * 1024 }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "live: needs a reachable Postgres (POSTGRES_URL); run with --run-ignored"]
async fn scalar_types() -> Result<()> {
    let conn = connect().await?;

    let rows = conn
        .query(
            "SELECT $1::int4 AS i4, $2::int8 AS i8, $3::oid AS u32, $4::float4 AS f4, \
             $5::float8 AS f8, $6::text AS txt, $7::bool AS b, $8::bytea AS bin, \
             $9::int8 AS u64_clamped"
                .to_owned(),
            vec![
                Value::Int32(Some(42)),
                Value::Int64(Some(i64::MAX)),
                Value::Uint32(Some(u32::MAX)),
                Value::Float(Some(1.5)),
                Value::Double(Some(std::f64::consts::E)),
                Value::Str(Some("héllo, wörld".to_owned())),
                Value::Boolean(Some(true)),
                Value::Binary(Some(vec![0x00, 0x01, 0xFF])),
                Value::Uint64(Some(100)),
            ],
            Limits::default(),
        )
        .await?
        .rows;

    assert_eq!(rows.len(), 1, "one row returned");
    let row = &rows[0];
    assert_field(row, "i4", &Value::Int32(Some(42)));
    assert_field(row, "i8", &Value::Int64(Some(i64::MAX)));
    assert_field(row, "u32", &Value::Uint32(Some(u32::MAX)));
    assert_field(row, "f4", &Value::Float(Some(1.5)));
    assert_field(row, "f8", &Value::Double(Some(std::f64::consts::E)));
    assert_field(row, "txt", &Value::Str(Some("héllo, wörld".to_owned())));
    assert_field(row, "b", &Value::Boolean(Some(true)));
    assert_field(row, "bin", &Value::Binary(Some(vec![0x00, 0x01, 0xFF])));
    // uint64 is clamped into int8 on the way in, so it comes back as Int64.
    assert_field(row, "u64_clamped", &Value::Int64(Some(100)));
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "live: needs a reachable Postgres (POSTGRES_URL); run with --run-ignored"]
async fn mismatched_types() -> Result<()> {
    let conn = connect().await?;
    let rows = conn
        .query(
            "SELECT $1::int8 AS i32_bigint, $2::int4 AS i64_integer, \
             $3::float8 AS f32_double, $4::float4 AS f64_real, \
             $5::float8 AS i64_double, $6::int8 AS f64_bigint, \
             $7::timestamptz AS naive_tz, $8::timestamp AS tz_naive, \
             $9::bytea AS text_bytes, $10::text AS bytes_text, \
             $11::float8 AS f32_inf, $12::float4 AS f64_inf, $13::float4 AS f64_neg_inf"
                .to_owned(),
            vec![
                Value::Int32(Some(7)),
                Value::Int64(Some(42)),
                Value::Float(Some(0.5)),
                Value::Double(Some(0.25)),
                Value::Int64(Some(10)),
                Value::Double(Some(3.0)),
                Value::Timestamp(Some("2024-01-20 15:30:45".to_owned())),
                Value::Timestamp(Some("2024-01-20T15:30:45+02:00".to_owned())),
                Value::Str(Some("héllo".to_owned())),
                Value::Binary(Some("héllo".as_bytes().to_vec())),
                Value::Float(Some(f32::INFINITY)),
                Value::Double(Some(f64::INFINITY)),
                Value::Double(Some(f64::NEG_INFINITY)),
            ],
            Limits::default(),
        )
        .await?
        .rows;

    assert_eq!(rows.len(), 1, "one row returned");
    let row = &rows[0];
    assert_field(row, "i32_bigint", &Value::Int64(Some(7)));
    assert_field(row, "i64_integer", &Value::Int32(Some(42)));
    assert_field(row, "f32_double", &Value::Double(Some(0.5)));
    assert_field(row, "f64_real", &Value::Float(Some(0.25)));
    assert_field(row, "i64_double", &Value::Double(Some(10.0)));
    assert_field(row, "f64_bigint", &Value::Int64(Some(3)));
    assert_field(row, "naive_tz", &Value::Timestamp(Some("2024-01-20T15:30:45+00:00".to_owned())));
    assert_field(row, "tz_naive", &Value::Timestamp(Some("2024-01-20 13:30:45".to_owned())));
    assert_field(row, "text_bytes", &Value::Binary(Some("héllo".as_bytes().to_vec())));
    assert_field(row, "bytes_text", &Value::Str(Some("héllo".to_owned())));
    assert_field(row, "f32_inf", &Value::Double(Some(f64::INFINITY)));
    assert_field(row, "f64_inf", &Value::Float(Some(f32::INFINITY)));
    assert_field(row, "f64_neg_inf", &Value::Float(Some(f32::NEG_INFINITY)));
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "live: needs a reachable Postgres (POSTGRES_URL); run with --run-ignored"]
async fn empty_select() -> Result<()> {
    let conn = connect().await?;
    let selected = conn
        .query(
            "SELECT 1 AS one, 'x' AS two WHERE false".to_owned(),
            vec![],
            Limits { max_bytes: 0 },
        )
        .await?;
    assert_eq!(selected.columns, ["one", "two"]);
    assert!(selected.rows.is_empty(), "{:?}", selected.rows);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "live: needs a reachable Postgres (POSTGRES_URL); run with --run-ignored"]
async fn query_limits() -> Result<()> {
    let conn = connect().await?;
    let sql = "SELECT n FROM generate_series(1, 2) AS n ORDER BY n";
    let result = conn.query(sql.to_owned(), vec![], Limits::default()).await?;
    assert_eq!(result.rows.len(), 2);
    let size = result.rows.iter().map(Row::byte_size).sum::<u64>();

    let exact = conn.query(sql.to_owned(), vec![], Limits { max_bytes: size }).await?;
    assert_eq!(exact, result);

    for max_bytes in [size - 1, 0] {
        let err = conn
            .query(sql.to_owned(), vec![], Limits { max_bytes })
            .await
            .expect_err("the result exceeds the byte limit");
        assert!(
            matches!(err.downcast_ref::<Error>(), Some(Error::Invalid(_))),
            "{max_bytes}: {err}"
        );
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "live: needs a reachable Postgres (POSTGRES_URL); run with --run-ignored"]
async fn temporal_and_json() -> Result<()> {
    let conn = connect().await?;

    let json = r#"{"a":[1,2,null],"b":{"nested":true}}"#;
    let rows = conn
        .query(
            "SELECT $1::date AS d, $2::time AS t, $3::timestamp AS ts, \
             $4::timestamptz AS tstz, $5::jsonb AS jb, $6::json AS j"
                .to_owned(),
            vec![
                Value::Date(Some("2024-12-25".to_owned())),
                Value::Time(Some("14:30:45.123456".to_owned())),
                // Naive format binds as `timestamp`; RFC3339 binds as
                // `timestamptz` (into_param's format detection).
                Value::Timestamp(Some("2024-01-20 15:30:45.123".to_owned())),
                Value::Timestamp(Some("2024-01-20T15:30:45+02:00".to_owned())),
                Value::Str(Some(json.to_owned())),
                Value::Str(Some(json.to_owned())),
            ],
            Limits::default(),
        )
        .await?
        .rows;

    assert_eq!(rows.len(), 1, "one row returned");
    let row = &rows[0];
    assert_field(row, "d", &Value::Date(Some("2024-12-25".to_owned())));
    assert_field(row, "t", &Value::Time(Some("14:30:45.123456".to_owned())));
    assert_field(row, "ts", &Value::Timestamp(Some("2024-01-20 15:30:45.123".to_owned())));
    // The +02:00 offset is normalized to UTC by the tz-aware path.
    assert_field(row, "tstz", &Value::Timestamp(Some("2024-01-20T13:30:45+00:00".to_owned())));

    // JSON returns re-serialized text; compare structurally, not byte-for-byte.
    let expected: serde_json::Value = serde_json::from_str(json)?;
    for col in ["jb", "j"] {
        let field = row.fields.iter().find(|f| f.name == col).expect("json column");
        let Value::Str(Some(raw)) = &field.value else {
            panic!("column '{col}' should be Str(Some(..)), got {:?}", field.value);
        };
        let round_tripped: serde_json::Value = serde_json::from_str(raw)?;
        assert_eq!(round_tripped, expected, "column '{col}' structural round-trip");
    }
    Ok(())
}

// `uuid`, `numeric` and arrays read as text, and text binds to them. The
// uuid goes in uppercase and comes back as Postgres prints it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "live: needs a reachable Postgres (POSTGRES_URL); run with --run-ignored"]
async fn text_types() -> Result<()> {
    let conn = connect().await?;

    let rows = conn
        .query(
            "SELECT $1::uuid AS id, $2::numeric AS amount, $3::numeric AS whole, \
             $4::numeric AS approx, '-0.000120'::numeric AS small, \
             '123456789012345678901234567890.5'::numeric AS big, 0::numeric AS zero, \
             'NaN'::numeric AS nan, '-Infinity'::numeric AS neg_inf, \
             $5::text[] AS labels, $6::int8[] AS counts, $7::jsonb[] AS docs, \
             '{{1,2},{3,4}}'::int4[] AS grid, '{}'::text[] AS empty, \
             '{1.5,NaN,-Infinity}'::float8[] AS floats, '{0.1}'::float4[] AS narrow, \
             '{t,NULL}'::bool[] AS flags, \
             ARRAY['a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11'::uuid] AS ids, \
             '{1.50,-2}'::numeric[] AS amounts, \
             '{2024-01-20T15:30:45+02:00}'::timestamptz[] AS instants, \
             '[0:1]={7,8}'::int4[] AS shifted"
                .to_owned(),
            vec![
                Value::Str(Some("A0EEBC99-9C0B-4EF8-BB6D-6BB9BD380A11".to_owned())),
                Value::Str(Some("1234.5600".to_owned())),
                Value::Int64(Some(42)),
                Value::Double(Some(0.1)),
                Value::Str(Some(r#"["a","b \"c\" \\d",null,"NULL"]"#.to_owned())),
                Value::Str(Some("[1,-2,9223372036854775807]".to_owned())),
                Value::Str(Some(r#"[{"k":[1,2]},null,"x"]"#.to_owned())),
            ],
            Limits::default(),
        )
        .await?
        .rows;

    assert_eq!(rows.len(), 1, "one row returned");
    let row = &rows[0];
    let text = |value: &str| Value::Str(Some(value.to_owned()));
    assert_field(row, "id", &text("a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11"));
    assert_field(row, "amount", &text("1234.5600"));
    assert_field(row, "whole", &text("42"));
    assert_field(row, "approx", &text("0.1"));
    assert_field(row, "small", &text("-0.000120"));
    assert_field(row, "big", &text("123456789012345678901234567890.5"));
    assert_field(row, "zero", &text("0"));
    assert_field(row, "nan", &text("NaN"));
    assert_field(row, "neg_inf", &text("-Infinity"));
    assert_field(row, "labels", &text(r#"["a","b \"c\" \\d",null,"NULL"]"#));
    assert_field(row, "counts", &text("[1,-2,9223372036854775807]"));
    assert_field(row, "docs", &text(r#"[{"k":[1,2]},null,"x"]"#));
    assert_field(row, "grid", &text("[[1,2],[3,4]]"));
    assert_field(row, "empty", &text("[]"));
    assert_field(row, "floats", &text(r#"[1.5,"NaN","-Infinity"]"#));
    assert_field(row, "narrow", &text("[0.1]"));
    assert_field(row, "flags", &text("[true,null]"));
    assert_field(row, "ids", &text(r#"["a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11"]"#));
    assert_field(row, "amounts", &text(r#"["1.50","-2"]"#));
    assert_field(row, "instants", &text(r#"["2024-01-20T13:30:45+00:00"]"#));
    assert_field(row, "shifted", &text("[7,8]"));
    Ok(())
}

// Each written value is read back from a table, so the column's type, not a
// cast in the select list, is what the backend reads.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "live: needs a reachable Postgres (POSTGRES_URL); run with --run-ignored"]
async fn text_types_stored() -> Result<()> {
    let conn = connect().await?;
    conn.execute(
        "CREATE TEMP TABLE live_text (id uuid, amount numeric(10, 2), tags text[], \
         counts bigint[])"
            .to_owned(),
        vec![],
    )
    .await?;

    let row = |id: Option<&str>, amount: Value, tags: Option<&str>| {
        vec![
            Value::Str(id.map(str::to_owned)),
            amount,
            Value::Str(tags.map(str::to_owned)),
            Value::Str(Some("[3,4]".to_owned())),
        ]
    };
    let insert = "INSERT INTO live_text (id, amount, tags, counts) VALUES ($1, $2, $3, $4)";
    let counts = conn
        .batch(vec![
            statement(
                insert,
                row(
                    Some("a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11"),
                    Value::Str(Some("19.9".to_owned())),
                    Some(r#"["x","y"]"#),
                ),
            ),
            statement(insert, row(None, Value::Int32(Some(7)), None)),
        ])
        .await?;
    assert_eq!(counts, [1, 1]);

    let rows = conn
        .query(
            "SELECT id, amount, tags, counts FROM live_text ORDER BY id NULLS LAST".to_owned(),
            vec![],
            Limits::default(),
        )
        .await?
        .rows;
    assert_eq!(rows.len(), 2, "both rows read back");
    let text = |value: &str| Value::Str(Some(value.to_owned()));
    assert_field(&rows[0], "id", &text("a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11"));
    assert_field(&rows[0], "amount", &text("19.90"));
    assert_field(&rows[0], "tags", &text(r#"["x","y"]"#));
    assert_field(&rows[0], "counts", &text("[3,4]"));
    assert_field(&rows[1], "id", &Value::Str(None));
    assert_field(&rows[1], "amount", &text("7.00"));
    assert_field(&rows[1], "tags", &Value::Str(None));

    let rows = conn
        .query(
            "SELECT amount FROM live_text WHERE id = $1".to_owned(),
            vec![Value::Str(Some("a0eebc99-9c0b-4ef8-bb6d-6bb9bd380a11".to_owned()))],
            Limits::default(),
        )
        .await?
        .rows;
    assert_eq!(rows.len(), 1, "a uuid parameter matches");
    Ok(())
}

// `vector` is pgvector's, so the server needs the extension available.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "live: needs a reachable Postgres with pgvector (POSTGRES_URL); run with --run-ignored"]
async fn vector_type() -> Result<()> {
    let conn = connect().await?;
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector".to_owned(), vec![]).await?;

    let rows = conn
        .query(
            "SELECT $1::vector AS bound, '[1e-7,3,-0.5]'::vector AS literal, \
             NULL::vector AS missing"
                .to_owned(),
            vec![Value::Str(Some("[0.12, -0.04, 3]".to_owned()))],
            Limits::default(),
        )
        .await?
        .rows;

    assert_eq!(rows.len(), 1, "one row returned");
    let row = &rows[0];
    assert_field(row, "bound", &Value::Str(Some("[0.12,-0.04,3]".to_owned())));
    assert_field(row, "literal", &Value::Str(Some("[0.0000001,3,-0.5]".to_owned())));
    assert_field(row, "missing", &Value::Str(None));
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "live: needs a reachable Postgres (POSTGRES_URL); run with --run-ignored"]
async fn nulls() -> Result<()> {
    let conn = connect().await?;

    let rows = conn
        .query(
            "SELECT $1::int4 AS i4, $2::text AS txt, $3::timestamptz AS tstz, \
             $4::bytea AS bin, $5::jsonb AS jb"
                .to_owned(),
            vec![
                Value::Int32(None),
                Value::Str(None),
                Value::Timestamp(None),
                Value::Binary(None),
                Value::Str(None),
            ],
            Limits::default(),
        )
        .await?
        .rows;

    assert_eq!(rows.len(), 1, "one row returned");
    let row = &rows[0];
    assert_field(row, "i4", &Value::Int32(None));
    assert_field(row, "txt", &Value::Str(None));
    assert_field(row, "tstz", &Value::Timestamp(None));
    assert_field(row, "bin", &Value::Binary(None));
    assert_field(row, "jb", &Value::Str(None));
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "live: needs a reachable Postgres (POSTGRES_URL); run with --run-ignored"]
async fn uint64_overflow() -> Result<()> {
    let conn = connect().await?;

    let err = conn
        .query(
            "SELECT $1::int8 AS n".to_owned(),
            vec![Value::Uint64(Some(u64::MAX))],
            Limits::default(),
        )
        .await
        .expect_err("u64::MAX cannot clamp into int8");
    assert!(matches!(err.downcast_ref::<Error>(), Some(Error::Invalid(_))), "{err}");
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "live: needs a reachable Postgres (POSTGRES_URL); run with --run-ignored"]
async fn execute_affected_counts() -> Result<()> {
    // A single Connection wraps one pooled session, so the temp table is
    // visible to every statement in this test and dropped on session close.
    let conn = connect().await?;

    let created = conn
        .execute("CREATE TEMP TABLE live_exec (id int4 PRIMARY KEY, label text)".to_owned(), vec![])
        .await?;
    assert_eq!(created, 0, "DDL affects no rows");

    let inserted = conn
        .execute(
            "INSERT INTO live_exec (id, label) VALUES ($1, $2), ($3, $4)".to_owned(),
            vec![
                Value::Int32(Some(1)),
                Value::Str(Some("one".to_owned())),
                Value::Int32(Some(2)),
                Value::Str(Some("two".to_owned())),
            ],
        )
        .await?;
    assert_eq!(inserted, 2, "both tuples inserted");

    let updated = conn
        .execute(
            "UPDATE live_exec SET label = label || '!' WHERE id <= $1".to_owned(),
            vec![Value::Int32(Some(2))],
        )
        .await?;
    assert_eq!(updated, 2, "both rows updated");

    let rows = conn
        .query("SELECT id, label FROM live_exec ORDER BY id".to_owned(), vec![], Limits::default())
        .await?
        .rows;
    assert_eq!(rows.len(), 2, "both rows read back");
    assert_field(&rows[0], "id", &Value::Int32(Some(1)));
    assert_field(&rows[0], "label", &Value::Str(Some("one!".to_owned())));
    assert_field(&rows[1], "id", &Value::Int32(Some(2)));
    assert_field(&rows[1], "label", &Value::Str(Some("two!".to_owned())));
    Ok(())
}

// tokio-postgres logs through `log`, which the capture forwards as the
// host's subscriber does. Its `executing statement` lines are counted, so
// the test cannot pass because nothing was forwarded.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "live: needs a reachable Postgres (POSTGRES_URL); run with --run-ignored"]
async fn secret_params() -> Result<()> {
    const SECRET: &str = "omniaParamSecret42";
    let captured = Captured::install();
    let conn = connect().await?;
    let secret = || vec![Value::Str(Some(SECRET.to_owned()))];

    conn.query("SELECT $1::text AS secret".to_owned(), secret(), Limits::default()).await?;
    conn.execute("CREATE TEMP TABLE live_secrets (secret text)".to_owned(), vec![]).await?;
    conn.execute("INSERT INTO live_secrets (secret) VALUES ($1)".to_owned(), secret()).await?;
    conn.batch(vec![statement("UPDATE live_secrets SET secret = $1", secret())]).await?;

    let events = captured.events();
    for sql in ["SELECT $1::text AS secret", "INSERT INTO live_secrets", "UPDATE live_secrets"] {
        assert!(events.iter().any(|event| event.contains(sql)), "no line names {sql}: {events:#?}");
    }
    let bound = events.iter().filter(|event| event.contains("with parameters: [Text(..)]"));
    assert_eq!(bound.count(), 3, "tokio-postgres logged each bound statement: {events:#?}");
    for event in &events {
        assert!(!event.contains(SECRET), "a bound value reached a log line: {event}");
    }
    Ok(())
}

// The one-session pool hands the abandoned batch's session to the follow-up
// insert, which the backend pid confirms, and a second pool reads only what
// committed. A session left inside the batch's transaction would hold the
// follow-up insert uncommitted.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "live: needs a reachable Postgres (POSTGRES_URL); run with --run-ignored"]
async fn batch_abandoned() -> Result<()> {
    let mut options = ConnectOptions::load_env()?;
    options.default_pool.pool_size = 1;
    let single = Client::connect_with(options).await?;
    let observer = connect().await?;
    observer.execute("DROP TABLE IF EXISTS abandoned_items".to_owned(), vec![]).await?;
    observer
        .execute("CREATE TABLE abandoned_items (id BIGINT PRIMARY KEY)".to_owned(), vec![])
        .await?;
    let pid = backend_pid(&single.open("default".to_owned()).await?).await?;

    let insert = "INSERT INTO abandoned_items (id) VALUES ($1)";
    let batch = single.open("default".to_owned()).await?.batch(vec![
        statement(insert, vec![Value::Int64(Some(1))]),
        statement("SELECT pg_sleep(1)", vec![]),
    ]);
    let abandoned = tokio::time::timeout(Duration::from_millis(250), batch).await;
    assert!(abandoned.is_err(), "the batch finished inside its timeout: {abandoned:?}");

    let conn = single.open("default".to_owned()).await?;
    assert_eq!(conn.execute(insert.to_owned(), vec![Value::Int64(Some(2))]).await?, 1);
    assert_eq!(backend_pid(&conn).await?, pid, "the follow-up ran on another session");
    drop(conn);

    let rows = observer
        .query("SELECT id FROM abandoned_items".to_owned(), vec![], Limits::default())
        .await?
        .rows;
    assert_eq!(rows.len(), 1, "the observer read {rows:?}");
    assert_field(&rows[0], "id", &Value::Int64(Some(2)));
    observer.execute("DROP TABLE abandoned_items".to_owned(), vec![]).await?;
    Ok(())
}

async fn backend_pid(conn: &Arc<dyn Connection>) -> Result<i32> {
    let rows = conn
        .query("SELECT pg_backend_pid() AS pid".to_owned(), vec![], Limits::default())
        .await?
        .rows;
    let Value::Int32(Some(pid)) = rows[0].fields[0].value else {
        panic!("pg_backend_pid() is int4, got {:?}", rows[0].fields[0].value);
    };
    Ok(pid)
}

fn statement(sql: &str, params: Vec<Value>) -> Statement {
    Statement {
        sql: sql.to_owned(),
        params,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "live: needs a reachable Postgres (POSTGRES_URL); run with --run-ignored"]
async fn error_kinds() -> Result<()> {
    let client = Client::connect().await?;

    let err = client.open("undeclared".to_owned()).await.expect_err("an undeclared pool opens");
    assert!(matches!(err.downcast_ref::<Error>(), Some(Error::NotFound(_))), "{err}");

    let conn = client.open("default".to_owned()).await?;
    let err = conn
        .query("SELEKT 1".to_owned(), vec![], Limits::default())
        .await
        .expect_err("a misspelt query runs");
    assert!(matches!(err.downcast_ref::<Error>(), Some(Error::Invalid(_))), "{err}");

    let err = conn
        .execute("SELECT $1::int4".to_owned(), vec![])
        .await
        .expect_err("a statement runs without its parameter");
    assert!(matches!(err.downcast_ref::<Error>(), Some(Error::Invalid(_))), "{err}");

    let err = conn
        .batch(vec![
            statement("SELECT 1", vec![]),
            statement("SELECT $1::date", vec![Value::Date(Some("not a date".to_owned()))]),
        ])
        .await
        .expect_err("a malformed date binds");
    let at_position = matches!(
        err.downcast_ref::<Error>(),
        Some(Error::Invalid(message)) if message.contains("statement 2 of the batch")
    );
    assert!(at_position, "{err}");

    let mismatches = [
        ("SELECT $1::int4", Value::Int64(Some(3_000_000_000))),
        ("SELECT $1::int8", Value::Double(Some(1.5))),
        ("SELECT $1::float8", Value::Int64(Some((1_i64 << 53) + 1))),
        ("SELECT $1::int8", Value::Str(Some("12345678".to_owned()))),
        ("SELECT $1::date", Value::Int32(Some(7))),
    ];
    for (sql, value) in mismatches {
        let err = conn.query(sql.to_owned(), vec![value], Limits::default()).await.expect_err(sql);
        let names_parameter = matches!(
            err.downcast_ref::<Error>(),
            Some(Error::Invalid(message)) if message.contains("$1")
        );
        assert!(names_parameter, "{sql}: {err}");
    }

    let err = conn
        .query(
            "SELECT $1::text[]".to_owned(),
            vec![Value::Str(Some(r#"{"a":1}"#.to_owned()))],
            Limits::default(),
        )
        .await
        .expect_err("a JSON object binds to an array");
    let refused = matches!(
        err.downcast_ref::<Error>(),
        Some(Error::Invalid(message)) if message.contains("$1") && message.contains("JSON array")
    );
    assert!(refused, "{err}");

    for (sql, value) in [
        ("SELECT $1::uuid", "not-a-uuid"),
        ("SELECT $1::numeric", "12,5"),
        ("SELECT $1::int4[]", r#"["x"]"#),
        ("SELECT $1::int4[]", "[[1,2],[3]]"),
    ] {
        let err = conn
            .query(sql.to_owned(), vec![Value::Str(Some(value.to_owned()))], Limits::default())
            .await
            .expect_err(value);
        assert!(matches!(err.downcast_ref::<Error>(), Some(Error::Invalid(_))), "{value}: {err}");
    }

    // A refused row cancels its statement, and a cancel that arrives after the
    // statement ends can land on the next one, so each runs on a pool of its own.
    for sql in ["SELECT '1 day'::interval AS gap", "SELECT '{10.0.0.1}'::inet[] AS hosts"] {
        let err =
            connect().await?.query(sql.to_owned(), vec![], Limits::default()).await.expect_err(sql);
        let suggests_cast = matches!(
            err.downcast_ref::<Error>(),
            Some(Error::Unsupported(message)) if message.contains("::text")
        );
        assert!(suggests_cast, "{sql}: {err}");
    }
    Ok(())
}

// After `Client::connect` the pool holds one idle session, so the pid read
// here is the one the next checkout would reuse. The kill is issued from a
// second pool, which it leaves untouched.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "live: needs a reachable Postgres (POSTGRES_URL); run with --run-ignored"]
async fn terminated_backend() -> Result<()> {
    let client = Client::connect().await?;
    let pid = backend_pid(&client.open("default".to_owned()).await?).await?;

    let killed = connect()
        .await?
        .query(
            "SELECT pg_terminate_backend($1, 5000) AS killed".to_owned(),
            vec![Value::Int32(Some(pid))],
            Limits::default(),
        )
        .await?
        .rows;
    assert_field(&killed[0], "killed", &Value::Boolean(Some(true)));

    let rows = client
        .open("default".to_owned())
        .await?
        .query("SELECT 1".to_owned(), vec![], Limits::default())
        .await?
        .rows;
    assert_eq!(rows.len(), 1, "the next checkout replaces the terminated session");
    Ok(())
}
