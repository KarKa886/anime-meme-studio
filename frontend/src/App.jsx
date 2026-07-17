import { useCallback, useEffect, useState } from "react";

const API_BASE = "/api/v1";

const DEFAULT_BG = "https://images.unsplash.com/photo-1578632767115-351597cf7966?w=1920&q=80";

const DEFAULT_TEMPLATES = [
  { id: "shock", name: "震惊体", category: "classic", hot_score: 95 },
  { id: "workplace", name: "打工人", category: "funny", hot_score: 90 },
  { id: "cute_pet", name: "萌宠发言", category: "funny", hot_score: 88 },
  { id: "before_after", name: "前后对比", category: "trending", hot_score: 82 },
  { id: "big_text", name: "大字报", category: "funny", hot_score: 78 },
  { id: "confession", name: "表白墙", category: "trending", hot_score: 72 },
];

export default function App() {
  const [mouse, setMouse] = useState({ x: 0, y: 0 });
  const [image, setImage] = useState(null);
  const [imagePreview, setImagePreview] = useState(null);
  const [template, setTemplate] = useState("workplace");
  const [style, setStyle] = useState("auto");
  const [customText, setCustomText] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [styles, setStyles] = useState([]);
  const [templates] = useState(DEFAULT_TEMPLATES);
  const [hotWords, setHotWords] = useState([]);
  const [captions, setCaptions] = useState([]);
  const [captionLoading, setCaptionLoading] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [error, setError] = useState(null);
  const [tab, setTab] = useState("anime"); // "anime" | "caption"

  // ---- Init ----
  useEffect(() => { fetchStyles(); fetchHotWords(); }, []);
  const fetchStyles = async () => {
    try { const r = await fetch(`${API_BASE}/anime/styles`); const d = await r.json(); if (d.data?.styles) setStyles(d.data.styles); } catch {}
  };
  const fetchHotWords = async () => {
    try { const r = await fetch(`${API_BASE}/meme/hot-words`); const d = await r.json(); if (d.data?.top_words) setHotWords(d.data.top_words); } catch {}
  };

  // ---- Mouse parallax (background only) ----
  useEffect(() => {
    const onMove = (e) => setMouse({ x: (e.clientX / window.innerWidth - 0.5) * 2, y: (e.clientY / window.innerHeight - 0.5) * 2 });
    window.addEventListener("mousemove", onMove, { passive: true });
    return () => window.removeEventListener("mousemove", onMove);
  }, []);

  // ---- File ----
  const handleFile = useCallback((file) => {
    if (!file?.type?.startsWith("image/")) { setError("请上传图片文件 (JPEG/PNG/WEBP)"); return; }
    if (file.size > 10 * 1024 * 1024) { setError("文件太大，请控制在 10MB 以内"); return; }
    setError(null); setImage(file); setResult(null);
    const r = new FileReader(); r.onload = (e) => setImagePreview(e.target.result); r.readAsDataURL(file);
  }, []);
  const handleDrop = useCallback((e) => { e.preventDefault(); setDragOver(false); handleFile(e.dataTransfer?.files?.[0]); }, [handleFile]);
  const handleDragOver = useCallback((e) => { e.preventDefault(); setDragOver(true); }, []);
  const handleDragLeave = useCallback(() => setDragOver(false), []);

  // ---- Generate Anime ----
  const handleGenerateAnime = async () => {
    if (!image) { setError("请先上传一张照片"); return; }
    setError(null); setLoading(true); setResult(null);
    try {
      const form = new FormData();
      form.append("image", image); form.append("style", style);
      const r = await fetch(`${API_BASE}/anime/photo`, { method: "POST", body: form });
      const d = await r.json();
      if (d.code !== 0) throw new Error(d.message || "生成失败");
      setResult(d.data);
    } catch (err) { setError(err.message || "网络错误"); }
    finally { setLoading(false); }
  };

  // ---- Caption ----
  const handleGenerateCaption = async () => {
    if (!customText.trim()) { setError("请先输入你的心情/场景描述"); return; }
    setError(null); setCaptionLoading(true); setCaptions([]);
    try {
      const r = await fetch(`${API_BASE}/meme/caption/generate`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: customText.trim().slice(0, 200), style: "funny", count: 3 }),
      });
      const d = await r.json();
      if (d.code !== 0) throw new Error(d.message || "文案生成失败");
      setCaptions(d.data.captions || []);
    } catch (err) { setError(err.message || "文案生成失败"); }
    finally { setCaptionLoading(false); }
  };

  // ---- Keyboard ----
  useEffect(() => {
    const onKey = (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) handleGenerateAnime(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [handleGenerateAnime, image, style]);

  const px = mouse.x * -20, py = mouse.y * -15;

  return (
    <div className="relative min-h-screen flex flex-col items-center justify-center py-10 px-4">
      {/* ====== Background animation ====== */}
      <div className="fixed inset-0 bg-[#0a0a12] z-0" />
      <div
        className="fixed inset-0 z-[1] opacity-25"
        style={{
          backgroundImage: `url(${DEFAULT_BG})`,
          backgroundSize: "cover", backgroundPosition: "center",
          transform: `translate(${px * 0.6}px, ${py * 0.6}px) scale(1.15)`,
          willChange: "transform", transition: "transform 0.15s linear",
        }}
      />
      <div className="fixed inset-0 z-[2] opacity-50"
        style={{ background: "radial-gradient(ellipse at center, transparent 0%, rgba(10,10,18,0.85) 70%)" }} />

      {/* Floating light orbs (parallax) */}
      <div className="fixed inset-0 z-[3] pointer-events-none"
        style={{ transform: `translate(${px * 0.2}px, ${py * 0.2}px)`, transition: "transform 0.3s ease-out" }}>
        <div className="absolute rounded-full blur-3xl" style={{ width: 300, height: 300, left: "3%", top: "12%",
          background: "radial-gradient(circle, rgba(139,92,246,0.4), transparent)", animation: "orbPulse 6s ease-in-out infinite" }} />
        <div className="absolute rounded-full blur-3xl" style={{ width: 220, height: 220, right: "5%", top: "35%",
          background: "radial-gradient(circle, rgba(236,72,153,0.3), transparent)", animation: "orbPulse 8s ease-in-out infinite 2s" }} />
        <div className="absolute rounded-full blur-3xl" style={{ width: 200, height: 200, left: "50%", bottom: "15%",
          background: "radial-gradient(circle, rgba(6,182,212,0.2), transparent)", animation: "orbPulse 7s ease-in-out infinite 4s" }} />
      </div>

      {/* Sakura petals falling (CSS only, auto-animated) */}
      <div className="fixed inset-0 z-[4] pointer-events-none overflow-hidden">
        {[...Array(25)].map((_, i) => (
          <div key={i} className="absolute"
            style={{
              left: `${Math.random() * 100}%`, top: "-5%",
              width: `${8 + Math.random() * 14}px`, height: `${8 + Math.random() * 14}px`,
              background: `radial-gradient(circle at 30% 30%, rgba(255,183,197,${0.3 + Math.random() * 0.4}), transparent)`,
              borderRadius: "50% 0 50% 0",
              animation: `sakuraFall ${6 + Math.random() * 12}s linear ${Math.random() * 10}s infinite`,
            }}
          />
        ))}
      </div>

      {/* ====== Main content ====== */}
      <div className="relative z-10 flex flex-col items-center w-full max-w-[600px] mx-auto">
        {/* Header */}
        <header className="text-center mb-6">
          <h1 className="text-4xl md:text-5xl font-black tracking-tight bg-gradient-to-r from-purple-300 via-pink-200 to-purple-300 bg-clip-text text-transparent"
            style={{ filter: "drop-shadow(0 0 25px rgba(139,92,246,0.4))" }}>
            AnimeMemeStudio
          </h1>
          <p className="mt-2 text-sm text-white/30 tracking-[0.3em] uppercase">二次元覚醒 · 表情包生成</p>
        </header>

        {/* Card (static, no 3D tilt) */}
        <div className="w-full rounded-3xl glass-strong neon-ring p-6 md:p-8">
          {/* Mode Switcher */}
          <div className="flex gap-2 mb-6">
            {[
              { key: "anime", label: "🎨 动漫生成", desc: "照片转动漫表情包" },
              { key: "caption", label: "💬 AI 配文", desc: "朋友圈文案灵感" },
            ].map((t) => (
              <button key={t.key} onClick={() => { setTab(t.key); setResult(null); setError(null); }}
                className={`flex-1 px-4 py-3 rounded-2xl text-sm font-medium transition-all duration-300 ${
                  tab === t.key
                    ? "bg-white/12 text-white shadow-lg shadow-purple-500/15"
                    : "text-white/35 hover:text-white/60 hover:bg-white/5"
                }`}>
                <div>{t.label}</div>
                <div className="text-[10px] opacity-40 mt-0.5">{t.desc}</div>
              </button>
            ))}
          </div>

          {/* ======== TAB: 动漫生成 ======== */}
          {tab === "anime" && (
            <div className="space-y-5">
              <div
                onDrop={handleDrop} onDragOver={handleDragOver} onDragLeave={handleDragLeave}
                onClick={() => document.getElementById("fileInput")?.click()}
                className={`drop-zone relative w-full aspect-[16/9] max-h-56 rounded-2xl border-2 border-dashed
                  border-white/15 flex flex-col items-center justify-center gap-3 cursor-pointer group ${dragOver ? "drag-over" : ""}`}
                style={{ background: imagePreview ? `url(${imagePreview}) center/cover no-repeat` : "rgba(255,255,255,0.02)" }}>
                {!imagePreview && (<>
                  <div className="w-12 h-12 rounded-full bg-white/5 flex items-center justify-center group-hover:bg-white/10 transition-all">
                    <svg className="w-6 h-6 text-white/40 group-hover:text-white/70 transition-colors" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5"/>
                    </svg>
                  </div>
                  <p className="text-sm text-white/40 group-hover:text-white/60 transition-colors">拖拽照片到此处，或点击上传</p>
                  <p className="text-xs text-white/25">JPEG / PNG / WEBP · 最大 10MB</p>
                </>)}
                {imagePreview && (
                  <div className="absolute inset-0 rounded-2xl bg-black/40 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center">
                    <span className="text-sm text-white/80">点击更换照片</span>
                  </div>
                )}
                <input id="fileInput" type="file" accept="image/jpeg,image/png,image/webp" className="hidden" onChange={(e) => handleFile(e.target.files?.[0])} />
              </div>

              <div>
                <label className="block text-xs text-white/40 mb-1.5 ml-1">动漫风格</label>
                <select value={style} onChange={(e) => setStyle(e.target.value)}
                  className="w-full px-3 py-2 rounded-xl bg-white/5 border border-white/10 text-sm text-white/80
                    focus:outline-none focus:border-purple-500/50 focus:bg-white/8 transition-all appearance-none cursor-pointer">
                  <option value="auto" className="bg-gray-900">🤖 自动 (v3 Hayao)</option>
                  <option value="v3_hayao" className="bg-gray-900">⭐ 宫崎骏 v3</option>
                  <option value="v3_shinkai" className="bg-gray-900">⭐ 新海诚 v3</option>
                  {styles.filter(s => !['v3_hayao','v3_shinkai'].includes(s.id)).map((s) => (<option key={s.id} value={s.id} className="bg-gray-900">{s.name}</option>))}
                </select>
              </div>

              <button onClick={handleGenerateAnime} disabled={loading || !image}
                className="btn-shimmer relative w-full py-3.5 rounded-2xl font-bold text-lg
                  bg-gradient-to-r from-purple-600 via-pink-500 to-purple-600 text-white
                  shadow-2xl shadow-purple-500/30 hover:shadow-purple-500/50 hover:scale-[1.02]
                  active:scale-[0.98] disabled:opacity-40 disabled:cursor-not-allowed disabled:hover:scale-100
                  transition-all duration-300"
                style={{ backgroundSize: "200% 100%", backgroundPosition: "0% 0%" }}
                onMouseEnter={(e) => { e.currentTarget.style.backgroundPosition = "100% 0%"; }}
                onMouseLeave={(e) => { e.currentTarget.style.backgroundPosition = "0% 0%"; }}>
                {loading ? (
                  <span className="flex items-center justify-center gap-2">
                    <svg className="animate-spin w-5 h-5" viewBox="0 0 24 24"><circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none"/><path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"/></svg>
                    正在转换中...
                  </span>
                ) : (<span className="flex items-center justify-center gap-2"><span>✨</span>动 漫 化<span>✨</span></span>)}
              </button>
            </div>
          )}

          {/* ======== TAB: AI 配文 ======== */}
          {tab === "caption" && (
            <div className="space-y-4">
              <p className="text-xs text-white/30">发朋友圈想不到配什么字？告诉 AI 你的心情，帮你写文案 👇</p>
              <textarea value={customText} onChange={(e) => setCustomText(e.target.value)} maxLength={200} rows={3}
                placeholder="比如：周五下班了好开心、深夜emo了、今天被crush夸了..."
                className="w-full px-4 py-3 rounded-xl bg-white/5 border border-white/10 text-sm text-white/80
                  placeholder:text-white/20 focus:outline-none focus:border-purple-500/50 focus:bg-white/8 transition-all resize-none"/>

              <div className="flex gap-2">
                {["funny","cute","sarcastic","motivational","romantic"].map(s => (
                  <button key={s}
                    className="px-3 py-1.5 rounded-full text-xs bg-white/5 border border-white/8 text-white/40
                      hover:bg-white/10 hover:text-white/70 transition-all">{s}</button>
                ))}
              </div>

              <button onClick={handleGenerateCaption} disabled={captionLoading || !customText.trim()}
                className="btn-shimmer relative w-full py-3 rounded-2xl font-semibold
                  bg-gradient-to-r from-cyan-600 via-blue-500 to-cyan-600 text-white
                  shadow-xl shadow-cyan-500/25 hover:shadow-cyan-500/40 hover:scale-[1.02]
                  active:scale-[0.98] disabled:opacity-40 disabled:cursor-not-allowed transition-all duration-300"
                style={{ backgroundSize: "200% 100%" }}>
                {captionLoading ? (<span className="flex items-center justify-center gap-2"><svg className="animate-spin w-4 h-4" viewBox="0 0 24 24"><circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none"/><path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"/></svg>AI 创作中...</span>) : "🤖 生成文案"}
              </button>

              {captions.length > 0 && (
                <div className="space-y-2 reveal">
                  <p className="text-xs text-white/30 ml-1">点击复制到剪贴板</p>
                  {captions.map((c, i) => (
                    <button key={i} onClick={() => navigator.clipboard.writeText(c.text)}
                      className="w-full text-left px-4 py-3 rounded-xl bg-white/5 border border-white/10 text-sm text-white/70
                        hover:bg-white/10 hover:text-white hover:border-purple-500/30 transition-all duration-200 flex justify-between items-center">
                      <span>{c.text}</span>
                      <span className="text-[10px] text-white/15">{c.source === "ai_generated" ? "🤖AI" : "📋"}</span>
                    </button>
                  ))}
                  <p className="text-[10px] text-white/15 text-center">复制后去朋友圈粘贴即可</p>
                </div>
              )}
            </div>
          )}

          {/* Error */}
          {error && (<div className="mt-5 px-4 py-3 rounded-xl bg-red-500/10 border border-red-500/20 text-sm text-red-300 reveal">⚠️ {error}</div>)}

          {/* Result */}
          {result && (
            <div className="mt-6 reveal">
              <div className="h-px bg-gradient-to-r from-transparent via-white/10 to-transparent mb-5"/>
              <p className="text-xs text-white/30 mb-2 ml-1">✨ 生成结果</p>
              <a href={result.image_url} target="_blank" rel="noopener noreferrer" className="block">
                <div className="relative w-full aspect-[4/3] max-h-80 rounded-2xl overflow-hidden border border-white/10 hover:border-purple-500/30 transition-all duration-300 hover:scale-[1.01]"
                  style={{ background: `url(${result.image_url}) center/contain no-repeat`, backgroundColor: "rgba(0,0,0,0.3)" }}>
                  <div className="absolute bottom-0 inset-x-0 p-3 bg-gradient-to-t from-black/60 to-transparent">
                    <div className="flex items-center justify-between text-xs text-white/60">
                      <span>{result.width}×{result.height}</span>
                      <span>{result.processing_time_ms}ms</span>
                    </div>
                  </div>
                </div>
              </a>
              <a href={result.image_url} download className="mt-3 block w-full text-center py-2.5 rounded-xl bg-white/5 border border-white/10 text-sm text-white/60 hover:bg-white/10 hover:text-white transition-all">💾 下载表情包</a>
            </div>
          )}
        </div>

        <footer className="mt-8 text-center text-xs text-white/10">
          AnimeGANv3 ONNX · DeepSeek AI
        </footer>
      </div>
    </div>
  );
}
