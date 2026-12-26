//! Tunable prompt, helper library, weights and strategies.
use std::{io::ErrorKind, path::Path};

use crate::{search::Weights, store::Strategy, types::Result};

#[derive(Debug, Clone)]
pub struct Assets {
    pub root_system: String,
    pub helpers_js: String,
    pub weights: Weights,
    pub strategies: Vec<Strategy>,
}

impl Assets {
    /// Files present in `dir` replace the built-in ones.
    pub fn load(dir: Option<&Path>) -> Result<Self> {
        let read = |name: &str, builtin: &str| -> Result<String> {
            let Some(dir) = dir else {
                return Ok(builtin.to_owned());
            };
            match std::fs::read_to_string(dir.join(name)) {
                Err(e) if e.kind() == ErrorKind::NotFound && dir.is_dir() => Ok(builtin.to_owned()),
                other => Ok(other?),
            }
        };
        let assets = Self {
            root_system: read("root_system.md", include_str!("../assets/root_system.md"))?,
            helpers_js: read("helpers.js", include_str!("../assets/helpers.js"))?,
            weights: serde_json::from_str(&read(
                "weights.json",
                include_str!("../assets/weights.json"),
            )?)?,
            strategies: serde_json::from_str(&read(
                "strategies.json",
                include_str!("../assets/strategies.json"),
            )?)?,
        };
        assets.weights.validate()?;
        for strategy in &assets.strategies {
            strategy.validate()?;
        }
        Ok(assets)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn directory_overrides_only_the_files_it_has() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("root_system.md"), "custom").unwrap();
        let assets = Assets::load(Some(dir.path())).unwrap();
        assert_eq!(assets.root_system, "custom");
        assert_eq!(assets.helpers_js, include_str!("../assets/helpers.js"));
        assert!(Assets::load(Some(&dir.path().join("missing"))).is_err());
    }

    #[test]
    fn helpers_run_in_quickjs() {
        let runtime = rquickjs::Runtime::new().unwrap();
        let context = rquickjs::Context::full(&runtime).unwrap();
        let out: String = context.with(|ctx| {
            ctx.eval::<(), _>(
                r#"globalThis.sql = [];
                globalThis.memory = {
                  search: q => q === "a"
                    ? [{kind:"entries",id:1,sessionId:"s",seq:4,ts:"t",text:"one",score:1}]
                    : [{kind:"entries",id:2,sessionId:"s",seq:5,ts:"t",text:"two",score:1.5},
                       {kind:"entries",id:1,sessionId:"s",seq:4,ts:"t",text:"one",score:1}],
                  read: (s, n) => [n - 1, n, n + 1].map(seq => ({session_id:s, seq, ts:"t", text:"m\n" + seq})),
                  query: (q, o) => { sql.push(o.params); return {rows:[{seq:2},{seq:1}]}; },
                };"#,
            )
            .unwrap();
            ctx.eval::<(), _>(include_str!("../assets/helpers.js")).unwrap();
            ctx.eval(
                r#"const h = lib.multiSearch(["a", "b"]);
                JSON.stringify([h.map(x => x.id), h[0].matched, lib.timeline("5%_x").map(r => r.seq),
                  sql[0][0], lib.compact(lib.context(h))])"#,
            )
            .unwrap()
        });
        assert_eq!(
            out,
            r#"[[1,2],2,[1,2],"%5\\%\\_x%","[t s#3] m 3\n[t s#4] m 4\n[t s#5] m 5\n[t s#6] m 6"]"#
        );
    }
}
