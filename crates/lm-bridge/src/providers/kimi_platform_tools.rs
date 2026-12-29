//! The Kimi platform's web tools: `POST {base}/tools/search_pro` and
//! `POST {base}/tools/fetch`, authenticated with a pay-per-token key and
//! billed per call that finds something
//! (platform.kimi.ai/docs/guide/best-practices-for-web-search).

use reqwest::header::HeaderMap;
use serde::Deserialize;
use serde_json::json;

use crate::errors::LlmError;
use crate::providers::web_tools::{
    FETCH_TIMEOUT, SEARCH_TIMEOUT, SearchHit, bounded_line, post_json, titled_page,
};

/// How long the platform may search, in seconds: under [`SEARCH_TIMEOUT`],
/// so that its own answer about a timeout arrives.
const SEARCH_SECONDS: u64 = 25;
/// The longest a result's passages may be in the model's results, in
/// characters. A search gives five results.
const MAX_PASSAGES_CHARS: usize = 1_600;

#[derive(Deserialize)]
struct SearchResponse {
    #[serde(default)]
    search_results: Vec<SearchResult>,
}

/// One result: the page, and its passages on the query, best first.
#[derive(Deserialize)]
struct SearchResult {
    #[serde(flatten)]
    page: SearchHit,
    #[serde(default)]
    chunks: Vec<Passage>,
}

#[derive(Deserialize)]
struct Passage {
    #[serde(default)]
    text: String,
}

#[derive(Deserialize)]
struct FetchResponse {
    #[serde(default)]
    title: String,
    #[serde(default)]
    markdown: String,
}

/// A client for the web tools of one Kimi platform host.
#[derive(Debug, Clone)]
pub struct KimiPlatformTools {
    client: reqwest::Client,
    tools_url: String,
    api_key: String,
    headers: HeaderMap,
}

impl KimiPlatformTools {
    /// A client for the tools under `base_url` — the session's base URL,
    /// `/v1` included — with `api_key`, sending `headers` (the custom
    /// headers) with each request.
    pub fn new(base_url: &str, api_key: &str, headers: HeaderMap) -> Result<Self, LlmError> {
        Ok(Self {
            client: crate::http::client_builder().build()?,
            tools_url: format!("{}/tools", base_url.trim_end_matches('/')),
            api_key: api_key.to_string(),
            headers,
        })
    }

    /// Search the web for `query`. Each hit's snippet is the passages of the
    /// page the search found for the query, or the page's own snippet where
    /// it found none.
    pub async fn search(&self, query: &str) -> Result<Vec<SearchHit>, LlmError> {
        let body = json!({
            "text_query": query,
            "timeout_seconds": SEARCH_SECONDS,
        });
        let response: SearchResponse = post_json(
            self.request("search_pro"),
            "Kimi search",
            &body,
            SEARCH_TIMEOUT,
        )
        .await?;
        Ok(response
            .search_results
            .into_iter()
            .map(SearchResult::into_hit)
            .collect())
    }

    /// The page at `url` as Markdown, under its title when the content does
    /// not open with it.
    pub async fn fetch(&self, url: &str) -> Result<String, LlmError> {
        let page: FetchResponse = post_json(
            self.request("fetch"),
            "Kimi fetch",
            &json!({ "url": url }),
            FETCH_TIMEOUT,
        )
        .await?;
        if page.markdown.trim().is_empty() {
            return Err(LlmError::Provider(format!(
                "Kimi fetch gave no content for {url}"
            )));
        }
        Ok(titled_page(&page.title, page.markdown))
    }

    /// A request to the tool `tool`.
    fn request(&self, tool: &str) -> reqwest::RequestBuilder {
        self.client
            .post(format!("{}/{tool}", self.tools_url))
            .headers(self.headers.clone())
            .bearer_auth(&self.api_key)
    }
}

impl SearchResult {
    fn into_hit(self) -> SearchHit {
        let passages: Vec<&str> = self
            .chunks
            .iter()
            .map(|passage| passage.text.trim())
            .filter(|text| !text.is_empty())
            .collect();
        let text = if passages.is_empty() {
            self.page.snippet.clone()
        } else {
            passages.join(" … ")
        };
        SearchHit {
            snippet: bounded_line(&text, MAX_PASSAGES_CHARS),
            ..self.page
        }
    }
}

#[cfg(test)]
mod tests {
    use wiremock::matchers::{body_json, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;

    fn tools(server: &MockServer) -> KimiPlatformTools {
        let mut headers = HeaderMap::new();
        headers.insert("x-route", "blue".parse().unwrap());
        KimiPlatformTools::new(&format!("{}/v1/", server.uri()), "sk-test", headers).unwrap()
    }

    /// The search posts the query, and each hit carries the page's passages
    /// on it, or its snippet where the search found none.
    #[tokio::test]
    async fn search_gives_each_pages_passages() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/tools/search_pro"))
            .and(header("authorization", "Bearer sk-test"))
            .and(header("x-route", "blue"))
            .and(body_json(json!({
                "text_query": "kimi api endpoints",
                "timeout_seconds": 25,
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "search_results": [
                    {
                        "authority": "S",
                        "date": "2026-06-01",
                        "icon": "https://platform.kimi.ai/favicon.ico",
                        "mime": "text/html",
                        "site_name": "Kimi API Open Platform",
                        "snippet": "Documentation entry.",
                        "title": "API Overview",
                        "url": "https://platform.kimi.ai/docs/api/overview",
                        "chunks": [
                            {"text": "Chat completions,\nfiles and batch.", "score": 1.23},
                            {"text": "  ", "score": 1.1},
                            {"text": "Compatible with two protocols.", "score": 0.8}
                        ]
                    },
                    {
                        "title": "Short", "url": "https://s.example",
                        "snippet": "Only a snippet.", "site_name": "", "date": "", "chunks": []
                    }
                ]
            })))
            .expect(1)
            .mount(&server)
            .await;

        let hits = tools(&server).search("kimi api endpoints").await.unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].title, "API Overview");
        assert_eq!(hits[0].date.as_deref(), Some("2026-06-01"));
        assert_eq!(
            hits[0].snippet,
            "Chat completions, files and batch. … Compatible with two protocols."
        );
        assert_eq!(hits[1].snippet, "Only a snippet.");
    }

    /// A page's passages are cut to what five results may take together.
    #[test]
    fn long_passages_are_cut() {
        let result: SearchResult = serde_json::from_value(json!({
            "title": "T", "url": "https://t.example",
            "chunks": [{"text": "word ".repeat(300)}, {"text": "more ".repeat(300)}]
        }))
        .unwrap();
        let hit = result.into_hit();
        assert!(hit.snippet.ends_with('…'), "{}", hit.snippet);
        assert!(hit.snippet.chars().count() <= MAX_PASSAGES_CHARS + 1);
    }

    /// A fetched page comes back as its Markdown under its title.
    #[tokio::test]
    async fn fetch_gives_the_page_as_markdown() {
        let server = MockServer::start().await;
        for (url, markdown) in [
            ("https://example.com/a", "# Own heading\n\nText."),
            ("https://example.com/b", "Text."),
            ("https://example.com/c", " \n"),
        ] {
            Mock::given(method("POST"))
                .and(path("/v1/tools/fetch"))
                .and(body_json(json!({ "url": url })))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "url": url, "title": "The page", "markdown": markdown
                })))
                .mount(&server)
                .await;
        }
        let tools = tools(&server);
        assert_eq!(
            tools.fetch("https://example.com/a").await.unwrap(),
            "# Own heading\n\nText."
        );
        assert_eq!(
            tools.fetch("https://example.com/b").await.unwrap(),
            "# The page\n\nText."
        );
        let error = tools.fetch("https://example.com/c").await.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("gave no content for https://example.com/c"),
            "{error}"
        );
    }

    /// A failure names the tool, the status and the platform's message; a
    /// refused key has no message.
    #[tokio::test]
    async fn failures_name_the_status_and_the_reason() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/tools/search_pro"))
            .respond_with(ResponseTemplate::new(401))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/tools/fetch"))
            .respond_with(ResponseTemplate::new(404).set_body_json(json!({
                "error": {
                    "type": "markdown_not_found",
                    "message": "No text/markdown content found for the current URL."
                }
            })))
            .mount(&server)
            .await;
        let tools = tools(&server);
        let error = tools.search("q").await.unwrap_err().to_string();
        assert!(
            error.ends_with("Kimi search failed: HTTP 401 Unauthorized."),
            "{error}"
        );
        let error = tools
            .fetch("https://e.example")
            .await
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("Kimi fetch failed: HTTP 404 Not Found. No text/markdown content found"),
            "{error}"
        );
    }
}
