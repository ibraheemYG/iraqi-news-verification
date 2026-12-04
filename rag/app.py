import streamlit as st
import os
import sys
import asyncio

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(__file__))

# Import RAG modules
from rag_pipeline import RAGPipeline
from config import TRUSTED_CHANNELS, OFFICIAL_MINISTRY_CHANNELS
from constants import logger
from intelligence import reframe_confidence_label

# --- Page Configuration ---
st.set_page_config(
    page_title="Iraqi News Verifier | مُتحقق الأخبار العراقي",
    page_icon="🔎",
    layout="wide"
)

# --- Initialize RAG Pipeline ---
@st.cache_resource
def get_rag_pipeline():
    """Initialize RAG pipeline once and cache it"""
    return RAGPipeline()

rag = get_rag_pipeline()

ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "")

# --- Sidebar ---
with st.sidebar:
    st.title("🔎 حالة النظام")

    def _do_fetch(limit_per_channel: int, timeout_s: int, label: str):
        """Fetch from Telegram with the given depth, then upsert."""
        with st.spinner(f"جاري {label} من تيليجرام... قد يستغرق دقائق"):
            try:
                from telegram_reader import get_telegram_messages
                from vector_store import upsert_articles
                import concurrent.futures

                def _fetch_telegram():
                    return asyncio.run(get_telegram_messages(limit_per_channel=limit_per_channel))

                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    articles = pool.submit(_fetch_telegram).result(timeout=timeout_s)

                if not articles:
                    st.warning("⚠️ لم يتم العثور على أخبار")
                    return

                # progress bar during embedding (the slow part)
                prog = st.progress(0.0, text="تجهيز التضمين...")
                def _on_progress(processed, total, added):
                    if total > 0:
                        prog.progress(min(1.0, processed / total),
                                      text=f"تضمين {processed}/{total} — جديد: {added}")

                stats = upsert_articles(articles, progress_callback=_on_progress)
                prog.empty()

                st.success(
                    f"✅ جُلب {len(articles)} رسالة  •  "
                    f"جديد: {stats['added']}  •  مكرر متخطى: {stats['skipped']}"
                )
                logger.info(
                    f"Telegram fetch done: input={len(articles)}, "
                    f"new={stats['added']}, skipped={stats['skipped']}"
                )
            except concurrent.futures.TimeoutError:
                logger.error(f"Telegram fetch timed out after {timeout_s}s")
                st.error(f"❌ انتهت المهلة ({timeout_s} ثانية). جرّب الجلب السريع.")
            except Exception as e:
                logger.error(f"Telegram fetch error: {type(e).__name__}: {e}")
                st.error(f"❌ خطأ في الجلب: {e}")

    # --- Admin-only: Telegram fetch controls, hidden behind a password so
    # regular visitors never see/need a "fetch" step — the KB is already
    # populated and verification works immediately for them.
    is_admin = False
    if ADMIN_PASSWORD:
        with st.expander("🔐 لوحة الإدارة"):
            admin_pw = st.text_input("كلمة مرور المشرف", type="password", key="admin_pw")
            if admin_pw:
                if admin_pw == ADMIN_PASSWORD:
                    is_admin = True
                else:
                    st.error("كلمة مرور خاطئة")

    if is_admin:
        st.info("تحديث قاعدة البيانات من قنوات تيليجرام الموثوقة.")
        st.markdown("##### 📥 جلب الأخبار")

        # Quick fetch — last ~200 messages per channel, fast incremental top-up
        if st.button("⚡ جلب سريع  (200/قناة)", use_container_width=True):
            _do_fetch(limit_per_channel=200, timeout_s=180, label="الجلب السريع")

        # Deep fetch — dive into channel history for richer KB
        if st.button("🌊 جلب عميق  (2000/قناة)", use_container_width=True):
            _do_fetch(limit_per_channel=2000, timeout_s=900, label="الجلب العميق")

        st.caption(
            "💡 الجلب السريع للتحديث اليومي. الجلب العميق مرّة واحدة "
            "لبناء قاعدة تاريخية شاملة (يتخطّى الأخبار المخزّنة مسبقاً)."
        )

    st.markdown("---")
    
    # Status Check
    try:
        # Check if RAG is loaded
        if rag:
            st.success("✅ النظام جاهز")
        else:
            st.error("❌ خطأ في تحميل النظام")
    except:
        st.error("❌ خطأ في النظام")
        
    st.markdown("---")
    st.markdown("Powered by hybrid retrieval (Arabic sentence embeddings + TF-IDF), gpt-oss-120b on Groq, and Telethon.")
    
    # --- Memory Stats ---
    st.markdown("---")
    st.markdown("##### 🧠 ذاكرة النظام")
    try:
        from memory import get_query_stats
        stats = get_query_stats()
        if stats:
            stat_cols = st.columns(2)
            with stat_cols[0]:
                st.metric("إجمالي الاستعلامات", stats.get('total_queries', 0))
            with stat_cols[1]:
                st.metric("أنماط متكررة", stats.get('repeated_patterns', 0))
            
            # Recent queries
            recent = stats.get('recent', [])
            if recent:
                with st.expander("📋 آخر الاستعلامات"):
                    for r in recent:
                        st.caption(f"[{r['status']}] {r['query']}")
    except Exception as e:
        logger.warning(f"Stats display error: {e}")

# --- Main Page ---
st.title("🔎 مُتحقق الأخبار العراقي")

# --- Top News Ticker (Official Sources) ---
try:
    from vector_store import get_recent_official_news
    recent_news = get_recent_official_news(limit=4)
    
    if recent_news:
        st.markdown("###### 🏛️ أبرز الأخبار من المصادر الرسمية")
        cols = st.columns(len(recent_news))
        
        for i, news in enumerate(recent_news):
             with cols[i]:
                # Compact Card Design
                with st.container(border=True):
                    # Tooltip contains full body, Title is linked
                    short_title = news['title'][:55] + ".." if len(news['title']) > 55 else news['title']
                    st.markdown(f"**[{short_title}]({news['url']})**", help=news['body'])
                    st.caption(f"🗓 {news.get('date', '')[:10]}") # Only date portion
        st.divider()

except Exception as e:
    # Fail silently if db issue
    logger.warning(f"Ticker Error: {e}")

st.warning("⚠️ **ملاحظة:** هذا المشروع هو جزء من بحث ماجستير وقد لا تكون النتائج دقيقة دائمًا. يُستخدم لأغراض البحث والتجربة.")

# Input Area
with st.container(border=True):
    query_text = st.text_area(
        "ادخل النص هنا:",
        height=150,
        placeholder="مثال: البنك المركزي العراقي يطلق عملة رقمية جديدة..."
    )
    
    verify_button = st.button("تحقق الآن (Verify Now)", type="primary")

# Verification Logic
if verify_button:
    if not query_text.strip():
        st.warning("الرجاء إدخال نص للتحقق منه.")
    else:
        with st.spinner("...جاري التحقق من الخبر"):
            try:
                # Call RAG pipeline directly (no API needed)
                result = rag.verify_news(query_text)
                
                verdict = result.get("verdict", "")
                source_info = result.get("source")
                status = result.get("status", "unverified")
                confidence = result.get("confidence")
                cross_ref = result.get("cross_ref")
                intent_type = result.get("intent")

                # Display results in a new container
                with st.container(border=True):
                    # Use the status field returned from RAG
                    if status == "verified":
                        st.success("#### ✅ الخبر موثوق")
                    elif status == "answered":
                        st.info("#### 📖 إجابة السؤال")
                    elif status == "casual":
                        st.info("#### 💬 رسالة عابرة")
                    else:
                        st.error("#### ⚠️ الخبر غير مؤكد")
                    
                    # --- Confidence Bar ---
                    if confidence and confidence.get('overall') is not None:
                        conf_val = confidence['overall']
                        # Same reframing enhance_verdict() uses for the body text —
                        # otherwise a numerically high "evidence strength" score
                        # renders green right next to a red "unverified" box.
                        conf_label = reframe_confidence_label(status, confidence)

                        if status == "unverified":
                            conf_color = "🔴"
                        elif conf_val >= 70:
                            conf_color = "🟢"
                        elif conf_val >= 45:
                            conf_color = "🟡"
                        else:
                            conf_color = "🔴"

                        st.markdown(f"**{conf_color} درجة الثقة: {conf_val:.0f}% — {conf_label}**")
                        st.progress(min(1.0, conf_val / 100))
                    
                    # --- Cross-reference Info ---
                    if cross_ref and cross_ref.get('unique_sources', 0) > 0:
                        sup = cross_ref.get('supporting_count', 0)
                        contra = cross_ref.get('contradicting_count', 0)
                        total = cross_ref.get('unique_sources', 0)
                        
                        ref_parts = [f"📊 تحليل {total} مصدر(مصادر)"]
                        if sup > 0:
                            ref_parts.append(f"✅ {sup} مؤيّد")
                        if contra > 0:
                            ref_parts.append(f"⛔ {contra} معارض")
                        if cross_ref.get('has_official_support'):
                            ref_parts.append("🏛️ مدعوم رسمياً")
                        if cross_ref.get('has_official_contradiction'):
                            ref_parts.append("🏛️⛔ مصدر رسمي ينفي")
                        
                        st.caption(" | ".join(ref_parts))
                    
                    # Show details directly
                    st.markdown("---")
                    # Clean up the verdict text - remove ONLY the first line if it's a header with emoji
                    verdict_lines = verdict.strip().split('\n')
                    first_line = verdict_lines[0] if verdict_lines else ""
                    
                    # Only remove first line if it's JUST a status header (short line with emoji)
                    if len(first_line) < 30 and ('✅' in first_line or '⚠️' in first_line):
                        verdict_clean = '\n'.join(verdict_lines[1:]).strip()
                    else:
                        verdict_clean = verdict.strip()
                    
                    # Always show something
                    if verdict_clean:
                        st.markdown(verdict_clean)
                    else:
                        st.write(verdict)
                    
                    # --- Confidence Factor Breakdown (expandable) ---
                    if confidence and confidence.get('factors'):
                        with st.expander("📋 تفاصيل التقييم"):
                            factors = confidence['factors']
                            factor_labels = {
                                'similarity': 'التشابه الدلالي',
                                'source_agreement': 'اتفاق المصادر',
                                'source_count': 'عدد المصادر',
                                'official_support': 'دعم المصادر الرسمية',
                                'authority': 'سلطة المصدر',
                                'llm_confidence': 'تقييم الذكاء الاصطناعي',
                            }
                            for key, label in factor_labels.items():
                                val = factors.get(key, 0)
                                st.markdown(f"• **{label}**: {val}/100")
                            
                            if intent_type:
                                intent_labels = {
                                    'verifiable_claim': 'ادعاء قابل للتحقق',
                                    'direct_lookup':    'بحث مباشر',
                                    'out_of_scope':     'خارج النطاق',
                                    # backward-compat aliases (older DB records)
                                    'news_claim':   'ادعاء خبري',
                                    'question':     'سؤال',
                                    'holiday':      'عطلة/تعطيل',
                                    'price':        'أسعار',
                                    'comparison':   'مقارنة',
                                    'opinion':      'رأي',
                                    'casual':       'رسالة عابرة',
                                }
                                st.caption(f"🏷️ نوع الاستعلام: {intent_labels.get(intent_type, intent_type)}")

            except Exception as e:
                st.error(f"حدث خطأ غير متوقع: {e}")


# --- Footer: Source Channel Logos ---
st.divider()

st.markdown(
        """
<style>
.channel-strip {
    display: flex;
    gap: 12px;
    overflow-x: auto;
    padding: 6px 2px 2px 2px;
    scroll-snap-type: x mandatory;
}
.channel-item {
    width: 92px;
    flex: 0 0 auto;
    text-align: center;
    text-decoration: none;
    color: inherit;
    scroll-snap-align: start;
}
.channel-item img {
    width: 48px;
    height: 48px;
    border-radius: 50%;
    object-fit: cover;
    border: 1px solid rgba(0,0,0,0.12);
}
.channel-item .label {
    margin-top: 6px;
    font-size: 12px;
    opacity: 0.85;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
</style>
""",
        unsafe_allow_html=True,
)


def _render_channel_strip(channels: list[str]) -> None:
        # Deduplicate while preserving order
        seen = set()
        uniq = []
        for ch in channels:
                ch = (ch or "").strip()
                if not ch or ch in seen:
                        continue
                uniq.append(ch)
                seen.add(ch)

        items_html = []
        for username in uniq:
                channel_url = f"https://t.me/{username}"
                # Telegram provides a public userpic endpoint for many channels
                img_url = f"https://t.me/i/userpic/320/{username}.jpg"
                items_html.append(
                        f"""
<a class="channel-item" href="{channel_url}" target="_blank" rel="noopener noreferrer">
    <img src="{img_url}" alt="@{username}" loading="lazy" />
    <div class="label">@{username}</div>
</a>
"""
                )

        st.markdown(
                f"<div class='channel-strip'>{''.join(items_html)}</div>",
                unsafe_allow_html=True,
        )


st.caption("المصادر (التي نعتمد عليها في قاعدة المعرفة):")

if OFFICIAL_MINISTRY_CHANNELS:
        st.markdown("**🏛️ قنوات رسمية**")
        _render_channel_strip(OFFICIAL_MINISTRY_CHANNELS)

# Exclude official channels from this strip to avoid showing them twice
_official_set = set(OFFICIAL_MINISTRY_CHANNELS)
_non_official = [ch for ch in TRUSTED_CHANNELS if ch not in _official_set]
if _non_official:
    st.markdown("**📰 قنوات موثوقة**")
    _render_channel_strip(_non_official)
