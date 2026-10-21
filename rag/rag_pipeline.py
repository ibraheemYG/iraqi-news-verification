"""
RAG Pipeline - Optimized wrapper for Streamlit integration
Uses centralized constants, intelligence module, and improved efficiency
"""
from datetime import datetime, timedelta
from urllib.parse import urlparse
from typing import Optional, Tuple, Dict, List
import asyncio
from arabic_matching import contains_phrase

from telegram_reader import get_telegram_messages
from rag_arabert import generate_response, self_verify_response, LLMUnavailable
from vector_store import init_vector_store, upsert_articles, search
from constants import (
    logger, HOLIDAY_TERMS, TOMORROW_MARKERS, TODAY_MARKERS, YESTERDAY_MARKERS,
    ALL_IRAQ_MARKERS, SOME_PROVINCES_MARKERS, IRAQ_PROVINCES,
    ARABIC_DAYS, QUESTION_WORDS,
    TOPIC_KEYWORDS, URL_SOURCE_MAPPING
)
from intelligence import (
    classify_intent, Intent,
    cross_reference_sources, detect_stance,
    calculate_source_authority, calculate_confidence,
    determine_smart_status, enhance_verdict,
    rewrite_query_for_search, generate_alternative_queries,
    validate_grounding, check_factual_consistency, _llm_confirms,
)
from direct_answers import try_direct_answer
from memory import (
    init_memory, record_query,
    find_similar_past_query,
)


class RAGPipeline:
    """Main RAG Pipeline for news verification"""
    
    def __init__(self):
        """Initialize the RAG pipeline"""
        logger.info("Initializing RAG Pipeline...")
        init_vector_store()
        init_memory()
        logger.info("RAG Pipeline ready (with memory)")

    def _get_date_context(self, query: str) -> dict:
        """Analyze query for date references and return date context."""
        today = datetime.now()
        tomorrow = today + timedelta(days=1)
        yesterday = today - timedelta(days=1)
        
        context = {
            'today': today,
            'today_str': today.strftime('%Y-%m-%d'),
            'today_day': ARABIC_DAYS.get(today.strftime('%A'), ''),
            'tomorrow': tomorrow,
            'tomorrow_str': tomorrow.strftime('%Y-%m-%d'),
            'tomorrow_day': ARABIC_DAYS.get(tomorrow.strftime('%A'), ''),
            'target_date': None,
            'is_future_query': False,
            'date_filter_days': 3,
            'older_keep': 3
        }
        
        if any(contains_phrase(query, w) for w in ('بعد باجر', 'بعد باچر', 'بعد غد', 'بعد غداً')):
            context['target_date'] = today + timedelta(days=2)
            context['is_future_query'] = True
            context['date_filter_days'] = 2
            context['older_keep'] = 8
        elif any(contains_phrase(query, w) for w in TOMORROW_MARKERS):
            context['target_date'] = tomorrow
            context['is_future_query'] = True
            context['date_filter_days'] = 2
            context['older_keep'] = 8
            logger.debug(f"Detected 'tomorrow' query → {context['tomorrow_str']}")
            
        elif any(contains_phrase(query, w) for w in TODAY_MARKERS):
            context['target_date'] = today
            context['date_filter_days'] = 1
            logger.debug(f"Detected 'today' query → {context['today_str']}")
            
        elif any(contains_phrase(query, w) for w in YESTERDAY_MARKERS):
            context['target_date'] = yesterday
            context['date_filter_days'] = 2
            logger.debug(f"Detected 'yesterday' query")
        
        return context

    def _is_holiday_intent(self, query: str) -> bool:
        """Detect if user is asking about holidays/work suspension."""
        if not query:
            return False
        q = query.strip()
        
        holiday_markers = ['عطلة', 'تعطيل', 'إجازة', 'اجازة', 'تعليق',
                          'توقف الدوام', 'تعطيل الدوام', 'تعليق الدوام', 'الدوام',
                          'مدارس', 'مدرسة', 'جامعة', 'جامعات']
        time_markers = TOMORROW_MARKERS + TODAY_MARKERS + YESTERDAY_MARKERS
        
        return ((any(m in q for m in holiday_markers) and any(contains_phrase(q, t) for t in time_markers)) or 
                ('هل' in q and any(m in q for m in holiday_markers)))

    def _looks_like_question(self, query: str) -> bool:
        """Check if query is a question."""
        if not query:
            return False
        q = query.strip()
        if '?' in q or '؟' in q:
            return True
        return any(q == w or q.startswith(w + ' ') for w in QUESTION_WORDS)

    def _extract_provinces(self, text: str) -> list:
        """Extract Iraqi province names from text."""
        if not text:
            return []
        
        found = []
        for canonical, variants in IRAQ_PROVINCES.items():
            for v in variants:
                if v and v in text:
                    found.append(canonical)
                    break
        
        # Deduplicate while preserving order
        seen = set()
        return [p for p in found if not (p in seen or seen.add(p))]

    def _extract_holiday_answer(self, query: str, contexts: list, date_context: dict) -> Tuple[Optional[str], Optional[dict]]:
        """Try to deterministically answer holiday questions from retrieved contexts."""
        if not contexts:
            return None, None

        target_terms = []
        if date_context and date_context.get('target_date'):
            tomorrow_str = date_context.get('tomorrow_str', '')
            tomorrow_day = date_context.get('tomorrow_day', '')
            target_terms.extend(TOMORROW_MARKERS)
            if tomorrow_str:
                target_terms.append(tomorrow_str)
            if tomorrow_day:
                target_terms.append(tomorrow_day)

        for ctx in contexts:
            title = ctx.get('title', '') or ''
            body = ctx.get('body', '') or ''
            text = f"{title}\n{body}"

            if not any(t in text for t in HOLIDAY_TERMS):
                continue

            # Check date relevance
            date_ok = True
            if target_terms:
                ctx_date = ctx.get('date', '') or ''
                date_ok = (any(t in text for t in target_terms) or 
                          (ctx_date and date_context.get('tomorrow_str') and 
                           ctx_date.startswith(date_context['tomorrow_str'])))
            if not date_ok:
                continue

            provinces = self._extract_provinces(text)

            # Determine scope
            scope = 'unknown'
            if any(m in text for m in ALL_IRAQ_MARKERS):
                scope = 'all'
            elif provinces:
                scope = 'some'
            elif any(m in text for m in SOME_PROVINCES_MARKERS):
                scope = 'some_unspecified'

            # Check for exceptions
            exceptions = []
            if 'باستثناء' in text or 'ما عدا' in text or 'عدا' in text:
                exceptions = provinces

            url = ctx.get('url', '')
            source_info = {"url": url, "label": self._humanize_source(url)} if url else None

            # Build deterministic answer
            if scope == 'all' and exceptions:
                verdict = f"نعم، يوجد تعطيل غداً في عموم العراق باستثناء: {', '.join(exceptions)}."
                if url:
                    verdict += f"\nالمصدر: {url}"
                return verdict, source_info
            if scope == 'all':
                verdict = "نعم، يوجد تعطيل غداً في عموم العراق وجميع المحافظات."
                if url:
                    verdict += f"\nالمصدر: {url}"
                return verdict, source_info
            if scope == 'some' and provinces:
                verdict = f"نعم، يوجد تعطيل غداً في: {', '.join(provinces)} فقط."
                if url:
                    verdict += f"\nالمصدر: {url}"
                return verdict, source_info
            if scope == 'some_unspecified':
                verdict = "نعم، ذُكر تعطيل غداً في عدد من المحافظات."
                if url:
                    verdict += f"\nالمصدر: {url}"
                return verdict, source_info

        return None, None

    def _filter_holiday_contexts(self, contexts: list, date_context: dict) -> list:
        """Keep only contexts that are actual holiday announcements."""
        if not contexts:
            return []

        target_terms = []
        if date_context and date_context.get('target_date'):
            tomorrow_str = date_context.get('tomorrow_str', '')
            tomorrow_day = date_context.get('tomorrow_day', '')
            target_terms.extend(TOMORROW_MARKERS)
            if tomorrow_str:
                target_terms.append(tomorrow_str)
            if tomorrow_day:
                target_terms.append(tomorrow_day)

        filtered = []
        for ctx in contexts:
            text = f"{ctx.get('title', '')} {ctx.get('body', '')}"

            if not any(t in text for t in HOLIDAY_TERMS):
                continue

            if target_terms:
                ctx_date = ctx.get('date', '') or ''
                if not (any(t in text for t in target_terms) or 
                       (ctx_date and date_context.get('tomorrow_str') and 
                        ctx_date.startswith(date_context['tomorrow_str']))):
                    continue

            filtered.append(ctx)

        return filtered

    def _filter_by_date(self, contexts: list, date_context: dict) -> list:
        """Filter contexts to prioritize recent news."""
        if not contexts:
            return contexts
            
        today = date_context['today']
        filter_days = date_context['date_filter_days']
        cutoff_date = today - timedelta(days=filter_days)
        
        recent, older = [], []
        
        for ctx in contexts:
            date_str = ctx.get('date', '')
            if date_str and len(date_str) >= 10:
                try:
                    news_date = datetime.strptime(date_str[:10], '%Y-%m-%d')
                    if news_date >= cutoff_date:
                        recent.append(ctx)
                        continue
                except:
                    pass
            older.append(ctx)
        
        older_keep = int(date_context.get('older_keep', 3) or 3)
        filtered = recent + older[:older_keep]
        
        if recent:
            logger.debug(f"Date filter: {len(recent)} recent items (last {filter_days} days)")
        
        return filtered if filtered else contexts

    def verify_news(self, query_text: str, enable_rag: bool = True) -> dict:
        """
        Verify a news query against the knowledge base.
        Uses multi-factor intelligence: intent classification, contradiction
        detection, cross-referencing, and confidence scoring.
        
        Returns:
            dict with keys: verdict, source, status, confidence, cross_ref, intent
        """
        if not query_text or not query_text.strip():
            return {
                "verdict": "الرجاء إدخال نص للتحقق منه.",
                "source": None,
                "status": "unverified",
                "confidence": None,
                "cross_ref": None,
                "intent": None,
            }
        
        # Get date context
        date_context = self._get_date_context(query_text.strip())

        # Use the raw query — AraBERT was pre-trained on naturally noisy Arabic
        # text and handles dialect/morphology well on its own. Hand-built slang
        # maps and stop-word lists hurt generalization without measurable gain.
        query = query_text.strip()
        logger.info(f"Query: '{query[:50]}...'")

        # --- INTENT CLASSIFICATION (3 classes only) ---
        intent, intent_conf = classify_intent(query)
        logger.info(f"Intent: {intent} (confidence={intent_conf:.2f})")

        # === DIRECT ANSWER: simple factual questions (date, time, day) ===
        direct = try_direct_answer(query, date_context)
        if direct:
            logger.info(f"Direct answer provided (intent={direct.get('intent')})")
            record_query(
                query=query, intent=Intent.DIRECT_LOOKUP,
                status=direct.get('status'), verdict=direct.get('verdict'),
                confidence=100, query_normalized=query,
            )
            return direct

        # Out-of-scope: greeting, opinion, command, gibberish → single uniform path
        if intent == Intent.OUT_OF_SCOPE:
            return {
                "verdict": "مرحباً! هذا النظام مخصص للتحقق من الأخبار. الرجاء إدخال خبر أو سؤال.",
                "source": None, "status": "casual",
                "confidence": None, "cross_ref": None, "intent": intent,
            }

        # Widen date window for future holiday queries (topic detection,
        # not intent — handled by _is_holiday_intent helper).
        if date_context.get('is_future_query') and self._is_holiday_intent(query):
            date_context['date_filter_days'] = max(date_context.get('date_filter_days', 2), 7)
            date_context['older_keep'] = max(date_context.get('older_keep', 8), 12)
        
        # === MEMORY: Check if we've answered this exact pattern before ===
        cached = find_similar_past_query(query_text.strip())
        if cached:
            logger.info(f"Memory cache hit (asked {cached['times_asked']}x, conf={cached['confidence']:.0f}%)")
            cached_result = {
                "verdict": f"💡 (من ذاكرة النظام)\n\n{cached['verdict']}",
                "source": None, "status": cached['status'],
                "confidence": {"overall": cached['confidence'], "level": "high",
                               "label": "من ذاكرة النظام", "factors": {}, "weights": {}},
                "cross_ref": None, "intent": intent,
            }
            record_query(
                query=query_text.strip(), intent=intent, status=cached['status'],
                verdict=cached['verdict'], confidence=cached['confidence'],
                query_normalized=query,
            )
            return cached_result
        
        # Search vector store
        contexts, is_relevant, best_sim = [], False, 0.0
        
        if enable_rag:
            # --- QUERY REWRITING: strip question wrappers / fillers ---
            search_query = rewrite_query_for_search(query)
            if search_query != query:
                logger.info(f"Query rewritten for search: '{query[:40]}' → '{search_query[:40]}'")

            contexts, is_relevant, best_sim = search(search_query, top_k=20)

            # Light fallback: if semantic search is weak, try generated alternatives.
            # We deliberately DROP the old keyword-based semantic expansion — the
            # whole point of using AraBERT embeddings is that synonyms already
            # land near each other in the embedding space.
            if best_sim < 0.55:
                alt_queries = generate_alternative_queries(search_query)
                for alt_q in alt_queries:
                    alt_contexts, alt_relevant, alt_sim = search(alt_q, top_k=6)
                    if alt_sim > best_sim:
                        seen_urls = {c.get('url') for c in contexts}
                        for ctx in alt_contexts:
                            if ctx.get('url') not in seen_urls:
                                contexts.append(ctx)
                                seen_urls.add(ctx.get('url'))
                        best_sim = max(best_sim, alt_sim)
                        is_relevant = is_relevant or alt_relevant

                if contexts:
                    contexts.sort(key=lambda x: x.get('similarity', 0), reverse=True)
                    contexts = contexts[:12]
                    logger.info(f"Multi-query fallback: best_sim improved to {best_sim:.3f}")
            
            # Filter by date if needed
            if date_context.get('target_date'):
                contexts = self._filter_by_date(contexts, date_context)
                if contexts:
                    best_sim = max(ctx.get('similarity', 0) for ctx in contexts)
                    is_relevant = best_sim >= 0.40  # relaxed threshold
            
            logger.info(f"Search: best_sim={best_sim:.3f}, relevant={is_relevant}, results={len(contexts)}")
        else:
            logger.info("Ablation Mode: RAG Disabled")

        # Holiday questions: strict filtering + deterministic fallback
        if enable_rag and self._is_holiday_intent(query) and self._looks_like_question(query_text):
            holiday_contexts = self._filter_holiday_contexts(contexts, date_context)
            if holiday_contexts:
                contexts = holiday_contexts
                best_sim = max((c.get('similarity', 0) for c in contexts), default=best_sim)
                is_relevant = True
            else:
                # No evidence found
                tomorrow_str = date_context.get('tomorrow_str') if date_context else None
                when = f"غداً ({tomorrow_str})" if tomorrow_str else "غداً"
                provinces_in_query = self._extract_provinces(query)
                scope_hint = f" في {', '.join(provinces_in_query)}" if provinces_in_query else ""
                msg = (
                    f"لم أجد في المصادر المتوفرة بياناً عن تعطيل الدوام{scope_hint} {when}.\n"
                    "اكتب اسم المحافظة/الوزارة لنتائج أدق." 
                )
                return {"verdict": msg, "source": None, "status": "answered",
                        "confidence": None, "cross_ref": None, "intent": intent}

        # Deterministic answer for holiday questions
        if enable_rag and self._is_holiday_intent(query) and self._looks_like_question(query_text) and contexts:
            extracted_verdict, extracted_source = self._extract_holiday_answer(query, contexts, date_context)
            if extracted_verdict:
                logger.info("Holiday answer extracted from sources")
                return {
                    "verdict": extracted_verdict,
                    "source": extracted_source,
                    "status": "answered",
                    "confidence": {"overall": 90, "level": "high", "label": "ثقة عالية",
                                   "factors": {}, "weights": {}},
                    "cross_ref": None,
                    "intent": intent,
                }
        
        # --- CROSS-REFERENCE ANALYSIS ---
        cross_ref = cross_reference_sources(query, contexts)
        logger.info(f"Cross-ref: agreement={cross_ref['agreement_level']}, "
                     f"support={cross_ref['supporting_count']}, "
                     f"contradict={cross_ref['contradicting_count']}")
        
        # --- SOURCE AUTHORITY ---
        best_authority = 1.0
        if contexts:
            for ctx in contexts[:5]:  # Check top 5
                auth = calculate_source_authority(query, ctx.get('url', ''))
                best_authority = max(best_authority, auth)
        
        # Generate LLM response
        logger.info("Generating LLM response...")
        try:
            verdict, is_question = generate_response(
                user_query=query,
                retrieved_context=contexts,
                is_relevant=is_relevant,
                enable_rag=enable_rag,
                date_context=date_context
            )
        except LLMUnavailable as e:
            # The model never answered. Returning a verdict here would be a
            # fabricated judgement -- an unreachable API is not evidence that a
            # claim is unverified -- so the caller gets an explicit error state
            # and evaluation runs can exclude the item instead of scoring it.
            logger.error(f"LLM unavailable: {e}")
            return {
                "verdict": "تعذّر الوصول إلى خدمة النموذج، ولم يصدر حكم على هذا الادعاء.",
                "source": None,
                "status": "error",
                "error": str(e),
                "confidence": None,
                "cross_ref": cross_ref,
                "intent": intent,
            }
        
        # --- PRELIMINARY CONFIDENCE (used to decide if heavy checks are needed) ---
        prelim_conf = calculate_confidence(
            best_sim=best_sim,
            cross_ref=cross_ref,
            intent=intent,
            source_authority=best_authority,
            verdict_text=verdict,
        )
        prelim_overall = prelim_conf.get('overall', 0)

        # --- SELF-VERIFICATION (conditional — only when borderline) ---
        # Skip when confidence is clearly high (>=75) — wastes an LLM call.
        # Skip when clearly low (<45) — verdict is already going to be unverified.
        # Run only in the ambiguous middle band where a second pass can help.
        if (is_relevant and contexts and enable_rag
                and 45 <= prelim_overall < 75):
            logger.info(f"Self-verification (conf={prelim_overall:.1f} is borderline)...")
            verified_verdict = self_verify_response(
                original_query=query,
                first_response=verdict,
                retrieved_context=contexts,
            )
            if verified_verdict != verdict:
                logger.info("Self-verification corrected the response")
                verdict = verified_verdict

        # --- EVIDENCE GROUNDING (only when low confidence — skip if already high) ---
        # Threshold aligned with validate_grounding(): grounded=True iff score >= 0.3
        grounding = None
        if is_relevant and contexts and prelim_overall < 65:
            grounding = validate_grounding(verdict, contexts)
            score = grounding.get('score', 1.0)
            if not grounding.get('grounded', True):
                logger.warning(f"Grounding check: LOW ({score:.0%})")
                # An explicit affirmation from the model is not overturned by a
                # low grounding score. Measured over 858 claims the score barely
                # separates the classes (true median 0.35 vs fake 0.31) and
                # actually INVERTS among claims the model affirmed (true 0.35 vs
                # fake 0.37) -- precisely the population this override acts on.
                # At the 0.30 cut it discarded 133 true claims to block 192
                # fakes, while the model alone already rejects 399 of the 430
                # fakes. Exempting affirmed claims scores identically to
                # deleting the override outright (89.39% either way), so the
                # check is kept for neutral and rejected verdicts, where it
                # still costs nothing, and dropped where it was doing harm.
                if score < 0.30 and not _llm_confirms(verdict):
                    verdict = "الحكم النهائي: غير مؤكد\nلم يتمكن النظام من إيجاد أدلة كافية في المصادر لتأكيد هذا الخبر."
                    is_relevant = False
            else:
                logger.info(f"Grounding check: OK ({score:.0%})")

        # --- FINAL CONFIDENCE (re-compute with possibly updated verdict) ---
        confidence = calculate_confidence(
            best_sim=best_sim,
            cross_ref=cross_ref,
            intent=intent,
            source_authority=best_authority,
            verdict_text=verdict,
        )
        
        logger.info(f"Confidence: {confidence['overall']:.1f}% ({confidence['label']})")
        
        # --- SMART STATUS DETERMINATION ---
        if not enable_rag:
            return {
                "verdict": verdict, "source": None, "status": "ablation_raw",
                "confidence": confidence, "cross_ref": cross_ref, "intent": intent,
            }

        status = determine_smart_status(
            is_question=is_question,
            best_sim=best_sim,
            confidence=confidence,
            cross_ref=cross_ref,
            verdict_text=verdict,
        )
        
        # --- FACTUAL CONSISTENCY OVERRIDE ---
        # A claim that swaps one province, ministry or figure for another keeps
        # almost the same retrieval score as the faithful version, so neither
        # similarity nor the LLM reliably catches it. When the claim conflicts
        # with its OWN supporting evidence inside a category, that is a factual
        # substitution and the claim cannot be called verified.
        consistency = None
        if enable_rag and contexts and status == "verified":
            consistency = check_factual_consistency(query, contexts, best_sim=best_sim)
            if not consistency.get("consistent", True):
                kinds = ", ".join(c["type"] for c in consistency["conflicts"])
                logger.info(f"Status: UNVERIFIED (factual conflict: {kinds})")
                status = "unverified"
                details = []
                for c in consistency["conflicts"]:
                    details.append(
                        f"تعارض في {c['type']}: الادعاء يذكر "
                        f"({', '.join(map(str, c['in_claim']))}) "
                        f"بينما المصادر تذكر ({', '.join(map(str, c['in_evidence']))})."
                    )
                verdict = "الحكم النهائي: غير مؤكد\n" + "\n".join(details) + "\n" + (verdict or "")

        logger.info(f"Smart Status: {status} (sim={best_sim:.3f}, conf={confidence['overall']:.1f}%)")

        # Build source info
        source_info = None
        if status in ("verified", "answered") and contexts:
            best_source = self._select_best_source(query_text.strip(), contexts)
            if best_source:
                url = best_source.get("url", "")
                source_info = {"url": url, "label": self._humanize_source(url)}
        
        # --- ENHANCED VERDICT ---
        final_verdict = enhance_verdict(
            raw_verdict=verdict,
            status=status,
            confidence=confidence,
            cross_ref=cross_ref,
            source_info=source_info,
        )
        
        # === MEMORY: Record this query for future learning ===
        record_query(
            query=query_text.strip(),
            intent=intent,
            status=status,
            verdict=final_verdict,
            confidence=confidence.get('overall') if confidence else None,
            best_sim=best_sim,
            source_url=source_info.get('url') if source_info else None,
            query_normalized=query,
        )
        
        return {
            "verdict": final_verdict,
            "source": source_info,
            "status": status,
            "confidence": confidence,
            "cross_ref": cross_ref,
            "intent": intent,
        }

    def _select_best_source(self, query: str, contexts: list) -> Optional[dict]:
        """Select best matching source based on topic relevance."""
        if not contexts:
            return None
        
        # Detect topic from query
        detected_topics = []
        for topic, keywords in TOPIC_KEYWORDS.items():
            if any(kw in query for kw in keywords):
                detected_topics.extend(keywords)
        
        if detected_topics:
            scored = []
            for ctx in contexts:
                text = f"{ctx.get('title', '')} {ctx.get('body', '')}"
                topic_matches = sum(1 for kw in detected_topics if kw in text)
                boosted_score = ctx.get('similarity', 0) + (topic_matches * 0.05)
                scored.append((boosted_score, ctx))
            
            scored.sort(key=lambda x: x[0], reverse=True)
            if scored:
                return scored[0][1]
        
        return contexts[0]
    
    def _humanize_source(self, url: str) -> str:
        """Convert URL to human-readable source label."""
        if not url:
            return "مصدر خارجي"
        
        if "t.me" in url:
            parts = url.split("/")
            if len(parts) > 3 and parts[3] and parts[3] != "c":
                return f"قناة @{parts[3]}"
            return "قناة تليجرام"
        
        domain = urlparse(url).netloc.lower().replace("www.", "")
        
        for key, label in URL_SOURCE_MAPPING.items():
            if key in domain:
                return label
        
        return f"موقع {domain}" if domain else "مصدر خارجي"
    


# For direct testing
if __name__ == "__main__":
    rag = RAGPipeline()
    
    test_query = "هل غداً عطلة؟"
    result = rag.verify_news(test_query)
    
    print("\n=== Test Result ===")
    print(f"Status: {result['status']}")
    print(f"Verdict: {result['verdict'][:200]}...")
    if result['source']:
        print(f"Source: {result['source']}")
