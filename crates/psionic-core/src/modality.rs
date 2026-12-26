//! Which modality a request is about, decided from explicit signals only: never from the wording of the prompt.

use crate::store::ProfileRecord;

/// Explicit signals the caller supplies.
#[derive(Debug, Clone, Copy, Default)]
pub struct ModalityRequest<'a> {
    pub profile_id: Option<&'a str>,
    pub workspace_tags: &'a [String],
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ModalityRoute {
    pub video: bool,
    pub ui: bool,
}

/// Decides the modality of a request; replace it with `UnifiedMemoryEngine::with_modality_router`.
pub trait ModalityRouter: Send + Sync {
    fn route(&self, profiles: &[ProfileRecord], request: &ModalityRequest<'_>) -> ModalityRoute;
}

/// Exact lookup of workspace tags (`video`, `ui`, optionally written `modality:video`) and of the kind of the
/// explicitly named profile.
#[derive(Debug, Clone, Copy, Default)]
pub struct TagModalityRouter;

impl ModalityRouter for TagModalityRouter {
    fn route(&self, profiles: &[ProfileRecord], request: &ModalityRequest<'_>) -> ModalityRoute {
        let mut route = ModalityRoute::default();
        for tag in request.workspace_tags {
            let tag = tag.trim().to_ascii_lowercase();
            match tag.strip_prefix("modality:").unwrap_or(&tag) {
                "video" => route.video = true,
                "ui" => route.ui = true,
                _ => {}
            }
        }
        if let Some(profile) = request
            .profile_id
            .and_then(|id| profiles.iter().find(|p| p.profile_id == id))
        {
            match profile.kind.as_str() {
                "video_content" => route.video = true,
                "web_product" | "brand_editorial" => route.ui = true,
                _ => {}
            }
        }
        route
    }
}
