"""Module 5: Evidence Evaluation Module.

False-negative-safe selective NLI cross-encoder verification with:
1. Cross-hop `(claim_id, passage_key)` deduplication (never re-scoring identical pairs).
2. Within-passage stance coherence (preventing an entailing Wikipedia article from
   self-contradicting via an unrelated background sentence window).
3. Entity-grounded contradiction filtering (distinguishing genuine contradictions,
   negations, and temporal/same-entity mismatches from different-entity distractors).
4. Full audit logging of every verified and skipped/filtered pair.
"""

import hashlib
import re
from typing import Any, Dict, List, Optional, Set, Tuple
from src.adaptive.graph import AdaptiveBeliefGraph, ClaimNode


class EvidenceEvaluator:
    """Selectively pairs claims with candidate evidence passages for NLI verification."""

    EXPLICIT_NEG_PATTERN = re.compile(
        r"\b(not|never|neither|nor|cannot|can't|didn't|doesn't|don't|isn't|aren't|wasn't|weren't|hasn't|haven't|hadn't|false|incorrect)\b"
    )

    IGNORE_ENTITIES = {
        "The", "A", "An", "This", "That", "These", "Those", "Yes", "No", "Answer",
        "Question", "Correct", "True", "False", "In", "On", "At", "To", "From", "By",
        "What", "Which", "Who", "Where", "When", "Why", "How", "Did", "Does", "Do",
        "Is", "Was", "Are", "Were", "Both", "Dr", "Mr", "Mrs", "Ms", "Prof", "Sir", "St",
        "You", "Your", "My", "He", "She", "It", "We", "They", "US", "UK",
        "American", "British", "English", "French",
        "German", "Canadian", "Italian", "Japanese", "Australian", "Russian", "Spanish",
        "Chinese", "Korean", "Indian", "Austrian", "Scottish", "Irish",
    }

    def __init__(
        self,
        theta_s: float = 0.50,
        theta_c: float = 0.50,
        verification_mode: str = "safe",  # safe | lexical_prefilter
    ):
        self.theta_s = theta_s
        self.theta_c = theta_c
        self.verification_mode = verification_mode
        self.verified_pairs: Set[Tuple[str, str]] = set()
        self.pair_audit_log: List[Dict[str, Any]] = []

    def reset_session(self) -> None:
        """Reset per-question verified-pair tracking and audit logs."""
        self.verified_pairs.clear()
        self.pair_audit_log.clear()

    @staticmethod
    def passage_key(passage: Dict[str, Any]) -> str:
        """Deterministic key identifying a unique passage (title + normalized content)."""
        title = str(passage.get("title", "")).strip()
        sents = passage.get("sentences")
        if isinstance(sents, list):
            text = " ".join(str(s).strip() for s in sents if str(s).strip())
        else:
            text = str(passage.get("text", "")).strip()
        digest = hashlib.md5(f"{title}||{text}".encode("utf-8")).hexdigest()[:12]
        return f"{title}#{digest}" if title else digest

    @classmethod
    def extract_claim_entities(cls, claim_text: str) -> List[str]:
        """Extract proper noun phrases and quoted entities (excluding pure numeric values/years)."""
        entities: List[str] = []
        quoted_spans: List[str] = []
        for qm in re.findall(r'"([^"]+)"', claim_text):
            q_clean = qm.strip(" .,!?;:")
            if len(q_clean) >= 2 and not re.fullmatch(r'\d+', q_clean) and re.search(r'[A-Z]', q_clean):
                if q_clean not in entities:
                    entities.append(q_clean)
                quoted_spans.append(qm)

        # Strip already-captured quoted entities before extracting unquoted spans so
        # multi-word titles like "Check It Out! with Dr. Steve Brule" aren't split into fragments.
        remainder = claim_text
        for qm in quoted_spans:
            remainder = remainder.replace(f'"{qm}"', " ")

        cap_pat = r'\b[A-Z0-9][a-zA-Z0-9/\'-]*(?:\s+(?:(?:de|du|des|la|le|les|von|van|der|den|of|and|the|di|da)\s+)*[A-Z0-9][a-zA-Z0-9/\'-]*)*\b'
        for cap in re.findall(cap_pat, remainder):
            cleaned = " ".join(w for w in cap.split() if w not in cls.IGNORE_ENTITIES).strip()
            if len(cleaned) >= 2 and not re.fullmatch(r'\d+', cleaned) and cleaned not in entities:
                entities.append(cleaned)

        return entities

    @classmethod
    def _passage_sentences(cls, passage: Dict[str, Any]) -> List[str]:
        """Extract clean sentence strings from passage."""
        sents = passage.get("sentences")
        if isinstance(sents, list):
            raw = " ".join(str(s).strip() for s in sents if str(s).strip())
        else:
            raw = str(passage.get("text", "")).strip()
        if not raw:
            return []
        return [s.strip() for s in re.split(r'(?<=[.!?])\s+', raw) if s.strip()]

    @classmethod
    def _entity_appears_in_text(cls, entity: str, text_lower: str) -> bool:
        """Return True iff entity (preserving numeric tokens like '10' in '10 Hudson Yards') matches text_lower."""
        ent_low = entity.lower().strip()
        if not ent_low:
            return False
        if re.search(rf"\b{re.escape(ent_low)}\b", text_lower):
            return True
        parts = [p for p in ent_low.split() if len(p) >= 3 or p.isdigit()]
        if len(parts) >= 2:
            # All significant/numeric tokens must appear so '10 Hudson Yards' never matches '15 Hudson Yards'
            return all(re.search(rf"\b{re.escape(p)}\b", text_lower) for p in parts)
        return False

    @classmethod
    def _has_relevant_negation(cls, claim_text: str, passage: Dict[str, Any]) -> bool:
        """Return True iff grammatical negation appears in a sentence mentioning the claim's subject/entities."""
        sents = cls._passage_sentences(passage)
        if not sents:
            return False
        entities = cls.extract_claim_entities(claim_text)
        claim_words = [
            w for w in re.findall(r'\b[a-z0-9]{4,}\b', claim_text.lower())
            if w not in {"that", "this", "with", "from", "were", "have", "been", "what", "which", "where", "when"}
        ]
        for sent in sents:
            sent_low = sent.lower()
            if not cls.EXPLICIT_NEG_PATTERN.search(sent_low):
                continue
            if entities:
                if any(cls._entity_appears_in_text(ent, sent_low) for ent in entities):
                    return True
            elif claim_words and any(re.search(rf"\b{re.escape(w)}\b", sent_low) for w in claim_words):
                return True
        return False

    @classmethod
    def is_entity_grounded_for_contradiction(cls, claim_text: str, passage: Dict[str, Any]) -> bool:
        """Verify whether a passage discusses the claim's entities before accepting a contradiction.

        Prevents DeBERTa cross-encoder from flagging irrelevant different-entity distractors
        (e.g., Glenn Chandler vs Carol Ann Duffy) as contradictions.
        """
        title = str(passage.get("title", "")).strip()
        base_title = re.sub(r'\s*\([^)]*\)', '', title).strip().lower()
        sents = passage.get("sentences")
        body = " ".join(str(s) for s in sents) if isinstance(sents, list) else str(passage.get("text", ""))
        full_lower = f"{title} {body}".lower()
        claim_lower = claim_text.lower()

        # 1. Extract claim entities first; only short-circuit on title if single-entity claim
        entities = cls.extract_claim_entities(claim_text)
        if len(entities) <= 1 and len(base_title) >= 3 and re.search(rf"\b{re.escape(base_title)}\b", claim_lower):
            return True

        # 2. Extracted claim entities appear in the passage
        if not entities:
            tokens = [
                w for w in re.findall(r'\b[a-z]{4,}\b', claim_lower)
                if w not in {"that", "this", "with", "from", "were", "have", "been", "answer", "question", "which", "where", "when"}
            ]
            return any(re.search(rf"\b{re.escape(tok)}\b", full_lower) for tok in tokens) if tokens else True

        matched_flags = [cls._entity_appears_in_text(ent, full_lower) for ent in entities]
        matched_entities = sum(1 for f in matched_flags if f)

        # For multi-entity claims, require >=2 entities unless primary entity or relevant negation is present
        if len(entities) >= 2:
            if matched_entities >= 2:
                return True
            if matched_entities >= 1 and base_title and base_title == entities[0].lower():
                return True
            return bool(matched_flags[0] and cls._has_relevant_negation(claim_text, passage))

        return matched_entities >= 1

    @classmethod
    def is_predicate_grounded_for_contradiction(cls, claim_text: str, passage: Dict[str, Any]) -> bool:
        """Verify that a passage addresses the claim's predicate/relation or contains negation.

        Prevents DeBERTa from treating silent omission in a related entity's article
        (e.g., Charles Hirshberg's bio not mentioning Joan Feynman's astrophysics career)
        as a contradiction.
        """
        sents = passage.get("sentences")
        body = " ".join(str(s) for s in sents) if isinstance(sents, list) else str(passage.get("text", ""))
        full_lower = f"{passage.get('title', '')} {body}".lower()

        # 1. Explicit negation / correction cues in entity-relevant sentences
        if cls._has_relevant_negation(claim_text, passage):
            return True

        # 2. Extract non-entity predicate tokens from claim (excluding entities & stopwords)
        ent_tokens = set()
        for ent in cls.extract_claim_entities(claim_text):
            for w in re.findall(r'[a-z0-9]+', ent.lower()):
                ent_tokens.add(w)

        stop_pred = {
            "the", "and", "that", "this", "from", "with", "were", "been", "have", "what",
            "which", "where", "when", "answer", "question", "correct", "both", "same",
            "is", "was", "are", "did", "does", "for", "into", "about", "there", "their",
            "film", "movie", "song", "album", "novel", "book", "character", "poet", "author",
            "writer", "play", "series", "team", "city", "country", "state", "year", "first",
        } | {e.lower() for e in cls.IGNORE_ENTITIES}
        claim_words = re.findall(r'[a-z0-9]+', claim_text.lower())
        pred_tokens = [w for w in claim_words if len(w) >= 3 and w not in stop_pred and w not in ent_tokens]

        if not pred_tokens:
            return True

        passage_words = set(re.findall(r'[a-z0-9]+', full_lower))
        passage_stems = {w[:4] for w in passage_words if len(w) >= 4}

        for pt in pred_tokens:
            if pt in passage_words:
                return True
            if len(pt) >= 4 and pt[:4] in passage_stems:
                return True

        return False

    def select_pairs_for_verification(
        self,
        graph: AdaptiveBeliefGraph,
        passages: List[Dict[str, Any]],
        only_critical: bool = True,
        max_pairs_budget: Optional[int] = None,
    ) -> List[Tuple[ClaimNode, Dict[str, Any]]]:
        """Select (claim, passage) pairs for NLI verification and log all skips."""
        critical_ids = {c.id for c in graph.answer_critical_claims()}
        all_claims = list(graph.claims.values())

        selected: List[Tuple[ClaimNode, Dict[str, Any]]] = []

        for claim in all_claims:
            is_critical = claim.id in critical_ids
            for passage in passages:
                p_key = self.passage_key(passage)
                pair_id = (claim.id, p_key)

                # 1. Cross-hop deduplication: skip already-verified exact pairs
                if pair_id in self.verified_pairs:
                    self.pair_audit_log.append({
                        "claim_id": claim.id,
                        "passage_key": p_key,
                        "action": "skipped",
                        "skip_reason": "already_verified_pair",
                        "is_critical": is_critical,
                    })
                    continue

                # 2. Defer non-critical background claims when only_critical=True
                if only_critical and not is_critical:
                    self.pair_audit_log.append({
                        "claim_id": claim.id,
                        "passage_key": p_key,
                        "action": "skipped",
                        "skip_reason": "non_critical_claim_deferred",
                        "is_critical": False,
                    })
                    continue

                # 3. Optional lexical pre-filter (disabled in default 'safe' mode)
                if self.verification_mode == "lexical_prefilter" and not is_critical:
                    claim_keywords = self._extract_claim_keywords(claim.text)
                    if not self._is_passage_relevant(passage, claim_keywords):
                        self.pair_audit_log.append({
                            "claim_id": claim.id,
                            "passage_key": p_key,
                            "action": "skipped",
                            "skip_reason": "topic_disjoint_filtered",
                            "is_critical": is_critical,
                        })
                        continue

                # 4. Enforce centralized NLI budget ceiling if provided
                if max_pairs_budget is not None and len(selected) >= max_pairs_budget:
                    self.pair_audit_log.append({
                        "claim_id": claim.id,
                        "passage_key": p_key,
                        "action": "skipped",
                        "skip_reason": "nli_budget_ceiling_reached",
                        "is_critical": is_critical,
                    })
                    continue

                selected.append((claim, passage))

        return selected

    def _extract_claim_keywords(self, text: str) -> Set[str]:
        """Extract lowercase significant words and proper nouns."""
        words = set(re.findall(r'\b[A-Za-z0-9\'-]{3,}\b', text.lower()))
        stop = {
            "the", "and", "that", "this", "from", "with", "were", "been", "have", "what",
            "which", "where", "when", "answer", "film", "born", "died", "city",
        }
        return words - stop

    def _is_passage_relevant(self, passage: Dict[str, Any], claim_keywords: Set[str]) -> bool:
        """Check if passage title or text shares keyword overlap with claim."""
        if not claim_keywords:
            return True
        title = passage.get("title", "").lower()
        title_words = set(title.split())
        if title_words & claim_keywords:
            return True

        text = passage.get("text", "")
        if isinstance(passage.get("sentences"), list):
            text = " ".join(passage["sentences"])
        text_lower = text.lower()
        return any(kw in text_lower for kw in claim_keywords)

    @classmethod
    def count_matched_entities(cls, claim_text: str, passage: Dict[str, Any]) -> Tuple[int, int]:
        """Return (total_claim_entities, matched_entities_in_passage)."""
        title = str(passage.get("title", "")).strip()
        sents = passage.get("sentences")
        body = " ".join(str(s) for s in sents) if isinstance(sents, list) else str(passage.get("text", ""))
        full_lower = f"{title} {body}".lower()
        entities = cls.extract_claim_entities(claim_text)
        matched = sum(1 for ent in entities if cls._entity_appears_in_text(ent, full_lower))
        return len(entities), matched

    def apply_verifications(
        self,
        graph: AdaptiveBeliefGraph,
        pairs_with_scores: List[Tuple[ClaimNode, Dict[str, Any], float, float]],
    ) -> None:
        """Register coherent, entity-grounded NLI score edges into the adaptive graph."""
        # Precompute strongly supported primary source base titles per claim (from graph + current batch)
        strong_support_titles: Dict[str, Set[str]] = {}
        for cid, claim in graph.claims.items():
            titles: Set[str] = set()
            for e in graph.edges:
                if e.target_id == cid and e.edge_type.value == "SUPPORTS" and e.weight >= 0.85:
                    ev = graph.evidence.get(e.source_id)
                    if ev and ev.title:
                        titles.add(re.sub(r'\s*\([^)]*\)', '', ev.title).strip().lower())
            strong_support_titles[cid] = titles

        for claim, passage, raw_ent, _raw_con in pairs_with_scores:
            if float(raw_ent) >= 0.85:
                t_norm = re.sub(r'\s*\([^)]*\)', '', str(passage.get("title", "")).strip()).lower()
                if t_norm:
                    strong_support_titles.setdefault(claim.id, set()).add(t_norm)

        for claim, passage, raw_ent, raw_con in pairs_with_scores:
            p_key = self.passage_key(passage)
            p_title = passage.get("title", "") or p_key
            p_text = passage.get("text", "") or " ".join(passage.get("sentences", []))
            con_base_title = re.sub(r'\s*\([^)]*\)', '', str(p_title)).strip().lower()
            claim_lower = claim.text.lower()

            p_ent = float(raw_ent)
            p_con = float(raw_con)
            filter_note = None

            # 1. Within-passage stance coherence: if a passage clearly entails the claim
            # (p_ent >= 0.75, or p_ent >= theta_s without relevant negation), unrelated background
            # windows in the same article must not inject a simultaneous self-contradiction.
            has_rel_neg = self._has_relevant_negation(claim.text, passage)
            if p_ent >= 0.75 or (p_ent >= self.theta_s and not has_rel_neg):
                if p_con >= self.theta_c:
                    filter_note = "suppressed_same_passage_background_contradiction"
                p_con = 0.0

            # 2. Entity-grounded & predicate-grounded contradiction filter:
            # Reject contradictions emitted on different-entity distractors or silent multi-hop omission.
            if p_con >= self.theta_c:
                has_parents = any(
                    e.source_id == claim.id and e.edge_type.value == "DEPENDS_ON"
                    for e in graph.edges
                )
                has_explicit_neg = has_rel_neg
                total_ents, matched_ents = self.count_matched_entities(claim.text, passage)
                strong_titles = strong_support_titles.get(claim.id, set())

                # Disambiguation mismatch check: e.g. "American Idol (season 16)" vs claim about "third season"
                paren_match = re.search(r'\(([^)]+)\)', str(p_title))
                paren_mismatch = False
                if paren_match:
                    paren_inner = paren_match.group(1).strip().lower()
                    paren_words = [tok for tok in re.findall(r'[a-z0-9]+', paren_inner) if len(tok) >= 2 and tok not in {"the", "and", "of"}]
                    digit_tokens = [tok for tok in paren_words if any(ch.isdigit() for ch in tok)]
                    if digit_tokens and not all(re.search(rf"\b{re.escape(dt)}\b", claim_lower) for dt in digit_tokens):
                        # Only suppress if this numeric/temporal disambiguation mismatches (unless claim says "third" vs "3" when base_title == "american idol (season 3)")
                        ordinal_map = {"1": "first", "2": "second", "3": "third", "4": "fourth", "5": "fifth"}
                        if not any(ordinal_map.get(dt) and ordinal_map[dt] in claim_lower for dt in digit_tokens):
                            paren_mismatch = True
                    elif paren_words and not any(tok in claim_lower for tok in paren_words) and strong_titles and con_base_title in strong_titles:
                        paren_mismatch = True

                if not self.is_entity_grounded_for_contradiction(claim.text, passage):
                    filter_note = "filtered_different_entity_distractor"
                    p_con = 0.0
                elif not self.is_predicate_grounded_for_contradiction(claim.text, passage):
                    filter_note = "filtered_omission_noise_no_predicate_overlap"
                    p_con = 0.0
                elif claim.is_answer_bearing and has_parents and not has_explicit_neg:
                    filter_note = "filtered_single_passage_omission_on_synthesis_claim"
                    p_con = 0.0
                elif strong_titles and not has_explicit_neg:
                    if total_ents >= 2 and matched_ents < total_ents:
                        filter_note = "filtered_secondary_omission_with_primary_support"
                        p_con = 0.0
                    elif paren_mismatch:
                        filter_note = "filtered_disambiguated_entity_distractor"
                        p_con = 0.0
                    elif con_base_title and con_base_title not in claim_lower and con_base_title not in strong_titles:
                        filter_note = "filtered_indirect_mention_distractor_with_primary_support"
                        p_con = 0.0

            p_neu = max(0.0, 1.0 - p_ent - p_con)

            graph.add_evidence(
                evidence_id=p_key,
                title=p_title,
                text=p_text,
                source_retriever=passage.get("source", "dense"),
            )
            graph.add_nli_verification(
                evidence_id=p_key,
                claim_id=claim.id,
                p_ent=p_ent,
                p_con=p_con,
                p_neu=p_neu,
                theta_s=self.theta_s,
                theta_c=self.theta_c,
            )
            self.verified_pairs.add((claim.id, p_key))
            entry = {
                "claim_id": claim.id,
                "passage_key": p_key,
                "action": "verified",
                "raw_ent": float(raw_ent),
                "raw_con": float(raw_con),
                "effective_ent": p_ent,
                "effective_con": p_con,
                "p_neu": p_neu,
                "theta_s": self.theta_s,
                "theta_c": self.theta_c,
            }
            if filter_note:
                entry["filter_note"] = filter_note
            self.pair_audit_log.append(entry)
