//! Lexical struggle scorer for the cascade router's observation tier.
//!
//! Loads a TF-IDF + logistic-regression artifact exported from quant-lab
//! (`scripts/export_lexical_model.py`) and scores exposed reasoning text for struggle
//! markers ("hmm", "wait", "let me re-", "actually", ...). This is the validated
//! mid-trajectory observation signal (cross-validated fail-AUC ~0.77 on NVIDIA SWE
//! traces) — a sparse linear dot product, no GPU and no model call.
//!
//! Scoring replicates scikit-learn exactly (verified to 1e-15): lowercase -> tokenize
//! (`\b\w\w+\b`) -> drop a-priori stopwords -> word 1-2 grams -> sublinear tf
//! (`1 + ln tf`) -> multiply idf -> L2 normalize -> `dot(coef) + intercept` -> sigmoid.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use serde::Deserialize;

/// One operating point exported with the model: a score threshold plus the flag rate and
/// failure precision it achieved in-sample, so the router can pick an escalation aggressiveness.
#[derive(Debug, Clone, Deserialize)]
pub struct ThresholdOption {
    pub threshold: f64,
    pub flag_rate: f64,
    pub failure_precision: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct StruggleModel {
    pub vocab: HashMap<String, usize>,
    pub idf: Vec<f64>,
    pub coef: Vec<f64>,
    pub intercept: f64,
    pub stopwords: Vec<String>,
    #[serde(default)]
    pub thresholds: HashMap<String, ThresholdOption>,
    #[serde(default)]
    pub cv_fail_auc: f64,
}

impl StruggleModel {
    pub fn from_json(raw: &str) -> Result<Self, String> {
        let model: Self =
            serde_json::from_str(raw).map_err(|e| format!("struggle model parse: {e}"))?;
        if model.idf.len() != model.coef.len() || model.idf.len() != model.vocab.len() {
            return Err(format!(
                "struggle model dimension mismatch: vocab={} idf={} coef={}",
                model.vocab.len(),
                model.idf.len(),
                model.coef.len()
            ));
        }
        Ok(model)
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("struggle model read {}: {e}", path.display()))?;
        Self::from_json(&raw)
    }

    /// Struggle probability in `[0, 1]` for a span of exposed reasoning text.
    pub fn score(&self, text: &str) -> f64 {
        let stop: HashSet<&str> = self.stopwords.iter().map(String::as_str).collect();
        let tokens = tokenize(text, &stop);
        // Count word unigrams and bigrams (bigrams join adjacent kept tokens with one space).
        let mut counts: HashMap<String, u32> = HashMap::new();
        for (i, tok) in tokens.iter().enumerate() {
            *counts.entry(tok.clone()).or_insert(0) += 1;
            if i + 1 < tokens.len() {
                let bg = format!("{} {}", tok, tokens[i + 1]);
                *counts.entry(bg).or_insert(0) += 1;
            }
        }
        // Sublinear tf * idf, accumulated only for in-vocabulary terms. Distinct count keys
        // map to distinct vocab indices, so each index is contributed exactly once.
        let mut feat: Vec<(usize, f64)> = Vec::new();
        for (term, tf) in &counts {
            if let Some(&j) = self.vocab.get(term.as_str()) {
                feat.push((j, (1.0 + (*tf as f64).ln()) * self.idf[j]));
            }
        }
        let norm = feat.iter().map(|(_, v)| v * v).sum::<f64>().sqrt();
        let norm = if norm > 0.0 { norm } else { 1.0 };
        let z = self.intercept
            + feat
                .iter()
                .map(|(j, v)| (v / norm) * self.coef[*j])
                .sum::<f64>();
        sigmoid(z)
    }

    /// Whether the score crosses an exported operating point (e.g. `"p80"`, `"p90"`).
    pub fn flags(&self, text: &str, operating_point: &str) -> bool {
        match self.thresholds.get(operating_point) {
            Some(opt) => self.score(text) >= opt.threshold,
            None => false,
        }
    }
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// Extract maximal runs of word characters of length >= 2 from lowercased text, dropping
/// stopwords. Equivalent to scikit-learn's `(?u)\b\w\w+\b` token pattern followed by
/// stop-word removal: `\w` is unicode alphanumeric plus `_`.
fn tokenize(text: &str, stop: &HashSet<&str>) -> Vec<String> {
    let lower = text.to_lowercase();
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for c in lower.chars() {
        if c.is_alphanumeric() || c == '_' {
            cur.push(c);
        } else {
            flush(&mut cur, stop, &mut tokens);
        }
    }
    flush(&mut cur, stop, &mut tokens);
    tokens
}

fn flush(cur: &mut String, stop: &HashSet<&str>, tokens: &mut Vec<String>) {
    if cur.chars().count() >= 2 && !stop.contains(cur.as_str()) {
        tokens.push(std::mem::take(cur));
    } else {
        cur.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tiny hand-computed artifact: two unigrams, no bigrams in vocab, identity-ish weights.
    fn tiny_model() -> StruggleModel {
        // vocab: "hmm"->0, "wait"->1 ; idf=[1,1] ; coef=[1,-1] ; intercept=0 ; no stopwords.
        StruggleModel {
            vocab: HashMap::from([("hmm".to_string(), 0), ("wait".to_string(), 1)]),
            idf: vec![1.0, 1.0],
            coef: vec![1.0, -1.0],
            intercept: 0.0,
            stopwords: vec![],
            thresholds: HashMap::new(),
            cv_fail_auc: 0.0,
        }
    }

    #[test]
    fn score_matches_hand_computed_tfidf_logreg() {
        let m = tiny_model();
        // "hmm hmm wait": tf(hmm)=2 -> 1+ln2, tf(wait)=1 -> 1. Bigrams "hmm hmm","hmm wait"
        // are out of vocab. feat = [1+ln2, 1]; norm = sqrt((1+ln2)^2 + 1).
        let a = 1.0 + 2.0_f64.ln();
        let norm = (a * a + 1.0).sqrt();
        let z = (a / norm) * 1.0 + (1.0 / norm) * -1.0;
        let expected = 1.0 / (1.0 + (-z).exp());
        assert!((m.score("hmm hmm wait") - expected).abs() < 1e-12);
    }

    #[test]
    fn empty_and_out_of_vocab_text_scores_sigmoid_intercept() {
        let m = tiny_model();
        // No in-vocab terms -> norm fallback 1, z = intercept = 0 -> sigmoid(0) = 0.5.
        assert!((m.score("completely unrelated prose") - 0.5).abs() < 1e-12);
        assert!((m.score("") - 0.5).abs() < 1e-12);
    }

    #[test]
    fn tokenizer_drops_stopwords_and_short_tokens() {
        let stop: HashSet<&str> = ["the", "and"].into_iter().collect();
        // "the" and "and" are stopwords; "a" is length 1; "I" lowercases to "i" length 1.
        let toks = tokenize("The cat and a I dog", &stop);
        assert_eq!(toks, vec!["cat".to_string(), "dog".to_string()]);
    }

    #[test]
    fn real_artifact_matches_python_reference_fixture() {
        // Reference score computed by the verified Python artifact scorer (1e-15 agreement
        // with scikit-learn). Artifact copied from quant-lab results/router/struggle_model.json.
        let raw = include_str!("struggle_model.json");
        let m = StruggleModel::from_json(raw).expect("artifact parses");
        let text = "Let me start by exploring the repository structure.\n I was exploring the repository. Let me continue by looking at the libnacl/__init__.py file.\n Let me look at the rest of the file, especially the box keypair function.\n Now let me look at the tests to see if there's a test that expects a specific behavior (e.g. tests/unit/test_raw_public.py). Also check whether `crypto_sign_seed_keypair` argument order is (pk, sk, seed) — yes.\n\nLet me check the test files for hints about naming, e.g. tests refe";
        let got = m.score(text);
        assert!(
            (got - 0.17643261).abs() < 1e-6,
            "score {got} != reference 0.17643261"
        );
        assert!(m.cv_fail_auc > 0.7, "artifact should carry its CV AUC");
    }
}
