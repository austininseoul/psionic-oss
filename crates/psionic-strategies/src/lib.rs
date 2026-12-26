//! Retrieval of a user's unannounced preferences from past agent sessions, with learned per-user strategies.
#![forbid(unsafe_code)]

pub mod embed;
pub mod search;
pub mod sql_guard;
pub mod store;
pub mod strategies;
pub mod submodel;
mod tuning;
pub mod types;
pub mod voice;

use std::path::Path;

use embed::{Embedder, StaticEmbedder};
use search::{Request, SearchMode, Searcher};
use sql_guard::Sandbox;
use store::Store;
use strategies::{Draft, State, Strategy};
use submodel::{NoModel, SubModel};
use types::{Entry, Result, Scope};

pub struct Engine {
    store: Store,
    embedder: StaticEmbedder,
    mode: SearchMode,
}

impl Engine {
    /// `path = None` keeps everything in memory.
    pub fn open(path: Option<&Path>, mode: SearchMode) -> Result<Self> {
        Ok(Self {
            store: path.map_or_else(Store::in_memory, Store::open)?,
            embedder: StaticEmbedder::new()?,
            mode,
        })
    }

    pub fn ingest(&mut self, scope: &Scope, entry: &Entry) -> Result<()> {
        let vec = self.embedder.embed_i8(&entry.text);
        self.store.ingest(scope, entry, &vec)
    }

    /// Returns how many strategies the session created or confirmed; 0 outside `full` and `rlm`.
    pub fn learn(
        &mut self,
        scope: &Scope,
        session: &str,
        query: &str,
        ts: i64,
        gold: &[i64],
    ) -> Result<usize> {
        if !matches!(self.mode, SearchMode::Full | SearchMode::Rlm) {
            return Ok(0);
        }
        let tried = self.store.tried(scope, query, ts)?;
        let saved = strategies::learn(&mut self.store, scope, session, query, ts, gold, &tried)?;
        if saved > 0 {
            self.store.forget_tried(scope, query, ts)?;
        }
        Ok(saved)
    }

    pub fn search(&self, scope: &Scope, request: &Request<'_>) -> Result<Vec<i64>> {
        self.search_with(scope, request, &NoModel)
    }

    /// As [`Engine::search`]; mode `rlm` may consult `model`, no other mode does.
    pub fn search_with(
        &self,
        scope: &Scope,
        request: &Request<'_>,
        model: &dyn SubModel,
    ) -> Result<Vec<i64>> {
        let found = Searcher {
            store: &self.store,
            embedder: &self.embedder,
            phrasing: &voice::FrameModel,
            model,
        }
        .search(scope, self.mode, request)?;
        if !found.phrased.is_empty() {
            self.store
                .remember_tried(scope, request.query, request.ts, &found.phrased)?;
        }
        Ok(found.ids)
    }

    pub fn save_strategy(
        &mut self,
        scope: &Scope,
        draft: &Draft,
        session: &str,
        ts: i64,
    ) -> Result<State> {
        strategies::save(&mut self.store, scope, draft, session, ts)
    }

    pub fn outcome(
        &mut self,
        scope: &Scope,
        name: &str,
        session: &str,
        success: bool,
        ts: i64,
    ) -> Result<State> {
        strategies::record_outcome(&mut self.store, scope, name, session, success, ts)
    }

    pub fn run_strategy(
        &self,
        scope: &Scope,
        name: &str,
        project: &str,
        query: &str,
        ts: i64,
    ) -> Result<Vec<i64>> {
        let strategy = strategies::get(&self.store, scope, name)?;
        let mut sandbox = Sandbox::new(&self.store.entries(scope, ts)?)?;
        strategies::execute(&mut sandbox, &strategy, query, project, ts)
    }

    pub fn strategies(&self, scope: &Scope) -> Result<Vec<Strategy>> {
        strategies::list(&self.store, scope)
    }
}
