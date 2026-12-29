//! What the vendors' web search and fetch clients share: the search result,
//! how results and pages read to the model, and the request itself.

use std::time::Duration;

use reqwest::header::{CONTENT_TYPE, HeaderValue};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::errors::LlmError;

/// A search may take this long.
pub(crate) const SEARCH_TIMEOUT: Duration = Duration::from_secs(30);
/// A fetch reads the page, so it gets longer.
pub(crate) const FETCH_TIMEOUT: Duration = Duration::from_secs(60);

/// One search result.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct SearchHit {
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub url: String,
    #[serde(default)]
    pub snippet: String,
    #[serde(default)]
    pub date: Option<String>,
    #[serde(default)]
    pub site_name: Option<String>,
}

/// Search results as the model reads them: title, site, date, URL and
/// snippet each, then how to cite them.
#[must_use]
pub fn format_hits(query: &str, hits: &[SearchHit]) -> String {
    if hits.is_empty() {
        return format!("No results for {query:?}.");
    }
    let mut out = String::new();
    for hit in hits {
        out.push_str(&format!("Title: {}\n", hit.title));
        if let Some(site) = hit.site_name.as_deref().filter(|s| !s.is_empty()) {
            out.push_str(&format!("Site: {site}\n"));
        }
        if let Some(date) = hit.date.as_deref().filter(|d| !d.is_empty()) {
            out.push_str(&format!("Date: {date}\n"));
        }
        out.push_str(&format!("URL: {}\nSnippet: {}\n\n", hit.url, hit.snippet));
    }
    out.push_str(
        "When you rely on a result in your answer, cite it inline as a markdown link, e.g. \
         [title](url).",
    );
    out
}

/// Send `body` with `request`, and read the JSON answer. A failure names
/// `action` ("DeepSeek search"), the status and the vendor's own message.
pub(crate) async fn post_json<T: DeserializeOwned>(
    request: reqwest::RequestBuilder,
    action: &str,
    body: &Value,
    timeout: Duration,
) -> Result<T, LlmError> {
    let response = request
        .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
        .timeout(timeout)
        .json(body)
        .send()
        .await?;
    let status = response.status();
    if !status.is_success() {
        let text = response.text().await.unwrap_or_default();
        let message = serde_json::from_str::<Value>(&text)
            .ok()
            .and_then(|error| error["error"]["message"].as_str().map(str::to_string))
            .unwrap_or(text);
        return Err(LlmError::Provider(
            format!("{action} failed: HTTP {status}. {message}")
                .trim()
                .to_string(),
        ));
    }
    Ok(response.json().await?)
}

/// The Markdown `content` of a page under its `title`, when the content does
/// not open with a heading of its own.
pub(crate) fn titled_page(title: &str, content: String) -> String {
    let title = title.trim();
    if title.is_empty() || content.trim_start().starts_with('#') {
        content
    } else {
        format!("# {title}\n\n{content}")
    }
}

/// `text` on one line and within `max` characters, with an ellipsis where it
/// was cut.
pub(crate) fn bounded_line(text: &str, max: usize) -> String {
    let line = one_line(text);
    let cut = cut_at_word(&line, max);
    if cut.len() < line.len() {
        format!("{cut}…")
    } else {
        line
    }
}

/// `text` on one line, each run of whitespace a single space.
pub(crate) fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// `text` within `max` characters, cut at the last whitespace before the
/// limit when there is one.
pub(crate) fn cut_at_word(text: &str, max: usize) -> &str {
    let Some((cut, _)) = text.char_indices().nth(max) else {
        return text;
    };
    let head = &text[..cut];
    head.rfind(char::is_whitespace)
        .map_or(head, |space| head[..space].trim_end())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_results_says_so() {
        assert_eq!(format_hits("q", &[]), "No results for \"q\".");
    }

    /// A result's text is put on one line and cut at a word, marked so.
    #[test]
    fn a_long_text_is_one_line_and_cut() {
        let text = format!("# Title\n...\n{}", "word ".repeat(400));
        let line = bounded_line(&text, 800);
        assert!(!line.contains('\n'));
        assert!(line.ends_with("word…"), "{line}");
        assert!(line.chars().count() <= 801);
        assert_eq!(bounded_line("Only  a\nsnippet.", 800), "Only a snippet.");
    }

    /// A page gets its title as a heading only where it opens with none.
    #[test]
    fn a_page_opens_with_one_heading() {
        assert_eq!(titled_page(" Plain ", "Body.".into()), "# Plain\n\nBody.");
        assert_eq!(titled_page("Plain", "\n# Own".into()), "\n# Own");
        assert_eq!(titled_page(" ", "Body.".into()), "Body.");
    }
}
