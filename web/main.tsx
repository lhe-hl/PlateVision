import React, { useEffect, useState, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  ScanLine,
  Scan,
  Upload,
  Download,
  ChartNoAxesCombined,
  History,
  SlidersHorizontal,
  LayoutDashboard,
  Image as Picture,
  ChevronRight,
  BookOpen,
  Maximize2,
  X,
  Copy,
  Check,
  Trash2,
  RotateCcw,
  Play,
  Eye,
  EyeOff,
  Clock3,
  ArrowRight,
  ClipboardList,
} from "lucide-react";
import "./font.css";
import "./style.css";
type Key = "cv" | "dl";
type Plate = {
  text: string;
  box: number[];
  crop: string;
  confidence: number;
  color: string;
};
type Route = { ms: number; locate: number; plates: Plate[] };
type Row = {
  id?: number;
  name: string;
  created?: string;
  cv: Route;
  dl: Route;
};
type Result = Row & {
  preview: string;
  width: number;
  height: number;
  stages: string[];
  params: Record<string, number>;
};
type Trial = {
  mode: string;
  level: number;
  route: Key;
  sample: string;
  found: number;
  total: number;
  missed: number;
  extra: number;
  correct: number;
  locate: number;
  ms: number;
  numbers: string;
};
const keys: Key[] = ["cv", "dl"];
const labels = { cv: "OpenCV", dl: "深度学习" };
const tabs = ["识别工作台", "算法实验室", "对比实验", "识别历史", "数据概览"];
const icons = [
  Scan,
  SlidersHorizontal,
  ChartNoAxesCombined,
  History,
  LayoutDashboard,
];
const stages = [
  "灰度化",
  "高斯滤波",
  "颜色分割",
  "Sobel 边缘",
  "二值化",
  "形态学处理",
  "轮廓筛选",
];
const hints = [
  "把 BGR 三个通道加权成一幅亮度图，方便计算相邻像素的差。",
  "用 5 × 5 高斯核平滑灰度图。观察车身反光处的细小纹理。",
  "从原图转到 HSV，选出蓝色和绿色。白色表示候选区域。",
  "沿水平方向求导，车牌字符的竖直笔画会变亮。",
  "把梯度超过阈值的像素变成白色，用于检查笔画密度。",
  "对颜色掩膜先闭后开，连通被文字切开的底色，移除细线。",
  "筛选矩形比例、颜色覆盖率和笔画分布，保留候选车牌。",
];
const modes: Record<string, string> = {
  original: "原图",
  brightness: "亮度系数",
  noise: "高斯噪声 σ",
  blur: "高斯模糊 σ",
  all: "全部条件",
};
const defaults = { sat: 65, edge: 65, kernel: 17 };
const samples: Record<string, string> = {
  blue: "普通蓝牌",
  green: "新能源绿牌",
  pair: "双车同框",
  empty: "无牌背景",
};
async function api(path: string, options?: RequestInit) {
  const r = await fetch("/api/" + path, options);
  if (!r.ok)
    throw Error(
      (await r.json().catch(() => null))?.detail ||
        "处理失败，请检查本地服务和模型文件",
    );
  return r.json();
}
function csv(name: string, rows: unknown[][]) {
  const encode = (x: unknown) => {
    let s = String(x ?? "");
    if (/^[=+@\-\t\r]/.test(s)) s = "'" + s;
    return '"' + s.replaceAll('"', '""') + '"';
  };
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob(
      ["\ufeff" + rows.map((r) => r.map(encode).join(",")).join("\r\n")],
      { type: "text/csv" },
    ),
  );
  a.download = name + ".csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 500);
}
function exportRows(rows: Row[]) {
  csv("PlateVision", [
    [
      "时间",
      "文件",
      "定位算法",
      "号码",
      "颜色",
      "读号分数",
      "位置",
      "定位毫秒",
      "总毫秒",
    ],
    ...rows.flatMap((r) =>
      keys.flatMap((k) =>
        (r[k].plates.length ? r[k].plates : [null]).map((p) => [
          r.created,
          r.name,
          labels[k],
          p?.text,
          p?.color,
          p?.confidence,
          p?.box.join(" "),
          r[k].locate,
          r[k].ms,
        ]),
      ),
    ),
  ]);
}
function App() {
  const [page, go] = useState(0),
    [obj, set] = useState<Result>(),
    [route, choose] = useState<Key>("cv");
  const [src, source] = useState("blue"),
    [busy, wait] = useState(""),
    [msg, tell] = useState(""),
    [list, history] = useState<Row[]>([]);
  const [stage, select] = useState(2),
    [show, boxes] = useState(true),
    [zoom, expand] = useState(""),
    [search, query] = useState("");
  const [params, edit] = useState(defaults),
    [queue, batch] = useState<Row[]>([]),
    [mode, change] = useState("all"),
    [trials, record] = useState<Trial[]>([]);
  const input = useRef<HTMLInputElement>(null),
    timer = useRef<number>(0),
    file = useRef<File | null>(null);
  const notify = (s: string) => {
    tell(s);
    clearTimeout(timer.current);
    timer.current = window.setTimeout(() => tell(""), 3500);
  };
  async function task(title: string, fn: () => Promise<void>) {
    if (busy) return;
    wait(title);
    try {
      await fn();
    } catch (e) {
      notify(String(e));
    } finally {
      wait("");
    }
  }
  function useResult(r: Result, key: string, f: File | null = null) {
    source(key);
    set(r);
    file.current = f;
    edit({ ...defaults, ...r.params });
    boxes(true);
  }
  function demo(k: string) {
    task("正在识别示例", async () => {
      useResult(await api("demo/" + k), k);
      batch([]);
    });
  }
  useEffect(() => {
    demo("blue");
  }, []);
  const refresh = async () => history(await api("history"));
  useEffect(() => {
    if (page >= 3) refresh().catch((e) => notify(String(e)));
  }, [page]);
  async function post(f: File, save: boolean, settings = defaults) {
    const data = new FormData();
    data.append("file", f);
    return api(
      "analyze?save=" +
        save +
        "&" +
        new URLSearchParams(
          Object.entries(settings).map(([k, v]) => [k, String(v)]),
        ),
      { method: "POST", body: data },
    );
  }
  function upload(files: File[]) {
    if (!files.length) return;
    task("正在识别", async () => {
      const rows: Row[] = [];
      let failed = 0;
      for (const [i, f] of files.entries()) {
        wait("正在识别 " + (i + 1) + " / " + files.length);
        try {
          const r = await post(f, true);
          useResult(r, "", f);
          rows.push({ id: r.id, name: r.name, cv: r.cv, dl: r.dl });
        } catch (e) {
          failed++;
          if (files.length === 1) throw e;
        }
      }
      batch(rows);
      go(0);
      if (failed) notify(failed + " 张图片未能处理");
    });
  }
  useEffect(() => {
    const paste = (e: ClipboardEvent) => {
      if (e.clipboardData?.files.length) upload([...e.clipboardData.files]);
    };
    const esc = (e: KeyboardEvent) => {
      if (e.key === "Escape") expand("");
    };
    window.addEventListener("paste", paste);
    window.addEventListener("keydown", esc);
    return () => {
      window.removeEventListener("paste", paste);
      window.removeEventListener("keydown", esc);
    };
  });
  function revisit(id: number) {
    task("读取记录", async () => {
      useResult(await api("history/" + id), "");
      go(0);
    });
  }
  function apply(p = params) {
    task("重新计算", async () => {
      if (!obj) return;
      const f =
        file.current ||
        new File(
          [
            await (
              await fetch(
                "/api/" +
                  (src ? "sample/" + src : "history/" + obj.id + "?raw=true"),
              )
            ).blob(),
          ],
          obj.name,
        );
      useResult({ ...(await post(f, false, p)), id: obj.id }, src, f);
    });
  }
  const filtered = list.filter((r) =>
    (
      r.name +
      " " +
      r.created +
      " " +
      keys.map((k) => r[k].plates.map((p) => p.text).join(" ")).join(" ")
    )
      .toLowerCase()
      .includes(search.toLowerCase()),
  );
  const head = (title: string, action?: React.ReactNode) => (
    <div className="between heading">
      <h1 className="ts-title">{title}</h1>
      {action}
    </div>
  );
  const stageStrip = obj && (
    <div className="strip">
      {obj.stages.map((url, i) => (
        <button
          key={url.slice(-32) + i}
          className={page === 1 && i === stage ? "selected" : ""}
          onClick={() => {
            select(i);
            go(1);
          }}
        >
          <img src={url} />
          <span>{stages[i]}</span>
        </button>
      ))}
    </div>
  );
  const results =
    obj &&
    keys.map((k) => (
      <section key={k} className={"route " + k}>
        <div className="between">
          <strong>
            <i />
            {labels[k]} 定位
          </strong>
          <small>
            <Clock3 />
            {obj[k].ms.toFixed(1)} ms
          </small>
        </div>
        {!obj[k].plates.length && <p>未检测到车牌</p>}
        {obj[k].plates.map((p, n) => (
          <button
            key={n}
            className="plate"
            onClick={() => {
              choose(k);
              boxes(true);
              expand(p.crop);
            }}
          >
            <img src={p.crop} alt="矫正结果" />
            <div>
              <b>{p.text || "未识别"}</b>
              <small>
                {p.color}　读号分数 {(p.confidence * 100).toFixed(1)}%
              </small>
            </div>
            <Maximize2 />
          </button>
        ))}
        <div className="between metrics">
          <span>定位 {obj[k].locate.toFixed(1)} ms</span>
          <span>后处理与读号 {(obj[k].ms - obj[k].locate).toFixed(1)} ms</span>
        </div>
      </section>
    ));
  return (
    <>
      <header>
        <div className="bar">
          <button className="brand" onClick={() => go(0)}>
            <span>
              <ScanLine />
            </span>
            PlateVision
          </button>
          <nav>
            {tabs.map((t, i) => {
              const Icon = icons[i];
              return (
                <button
                  key={t}
                  className={page === i ? "current" : ""}
                  onClick={() => go(i)}
                >
                  <Icon />
                  {t}
                </button>
              );
            })}
          </nav>
          <a className="report" href="/api/report" target="_blank">
            <BookOpen />
            课程报告
          </a>
        </div>
      </header>
      <main
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          upload([...e.dataTransfer.files]);
        }}
      >
        <input
          type="file"
          hidden
          multiple
          accept="image/jpeg,image/png,image/webp"
          ref={input}
          onChange={(e) => {
            upload([...(e.target.files || [])]);
            e.target.value = "";
          }}
        />
        {page <= 1 && (
          <>
            {head(
              tabs[page],
              <div className="actions">
                <button
                  disabled={!obj || !!busy}
                  onClick={() =>
                    exportRows(queue.length > 1 ? queue : obj ? [obj] : [])
                  }
                >
                  <Download />
                  导出 CSV
                </button>
                <button
                  className="primary ts-button"
                  disabled={!!busy}
                  onClick={() => input.current?.click()}
                >
                  <Upload />
                  上传图片
                </button>
              </div>,
            )}
            {obj && (
              <>
                <div className="grid">
                  <article className="viewer">
                    <div className="between">
                      <strong>
                        <Picture />
                        {page === 0 ? "图像预览" : stages[stage]}
                      </strong>
                      {page === 0 ? (
                        <div className="switch">
                          {keys.map((k) => (
                            <button
                              key={k}
                              className={route === k ? "on" : ""}
                              onClick={() => choose(k)}
                            >
                              {labels[k]}
                            </button>
                          ))}
                        </div>
                      ) : (
                        <a
                          download={stages[stage] + ".jpg"}
                          href={obj.stages[stage]}
                        >
                          <Download />
                          保存此图
                        </a>
                      )}
                    </div>
                    <div className="canvas">
                      <div className="frame">
                        <img
                          className="photo"
                          src={page ? obj.stages[stage] : obj.preview}
                          alt={obj.name}
                        />
                        {page === 0 &&
                          show &&
                          obj[route].plates.map(
                            ({ box: [x, y, r, b], text }, n) => (
                              <button
                                onClick={() =>
                                  expand(obj[route].plates[n].crop)
                                }
                                key={n}
                                className={"box " + route}
                                style={{
                                  left: (x / obj.width) * 100 + "%",
                                  top: (y / obj.height) * 100 + "%",
                                  width: ((r - x) / obj.width) * 100 + "%",
                                  height: ((b - y) / obj.height) * 100 + "%",
                                }}
                              >
                                <span
                                  style={
                                    y / obj.height < 0.12
                                      ? { top: "100%" }
                                      : { bottom: "100%" }
                                  }
                                >
                                  {text || "未识别"}
                                </span>
                              </button>
                            ),
                          )}
                      </div>
                      <div className="float">
                        {!page && (
                          <button title="切换标注" onClick={() => boxes(!show)}>
                            {show ? <Eye /> : <EyeOff />}
                          </button>
                        )}
                        <button
                          title="放大"
                          onClick={() =>
                            expand(page ? obj.stages[stage] : obj.preview)
                          }
                        >
                          <Maximize2 />
                        </button>
                      </div>
                    </div>
                    {page === 0 ? (
                      <>
                        <div className="between filename">
                          <span>{obj.name}</span>
                          <small>
                            {obj.width} × {obj.height} px
                          </small>
                        </div>
                        <div className="samples">
                          合成示例{" "}
                          {Object.entries(samples).map(([k, v]) => (
                            <button
                              className={src === k ? "active" : ""}
                              key={k}
                              onClick={() => demo(k)}
                            >
                              {v}
                            </button>
                          ))}
                        </div>
                      </>
                    ) : (
                      <p>{hints[stage]}</p>
                    )}
                  </article>
                  {page === 0 ? (
                    <article className="readout">
                      <div className="between">
                        <strong>
                          <ClipboardList />
                          识别结果
                        </strong>
                        <button
                          className="link"
                          title="复制两路读号"
                          onClick={async () => {
                            await navigator.clipboard.writeText(
                              keys
                                .map(
                                  (k) =>
                                    labels[k] +
                                    " " +
                                    obj[k].plates.map((p) => p.text).join(" "),
                                )
                                .join("\n"),
                            );
                            notify("已复制识别结果");
                          }}
                        >
                          <Copy />
                          复制
                        </button>
                      </div>
                      {results}
                      <button className="more" onClick={() => go(1)}>
                        查看算法过程 <ArrowRight />
                      </button>
                    </article>
                  ) : (
                    <article>
                      <strong>
                        <SlidersHorizontal />
                        OpenCV 参数
                      </strong>
                      {(Object.keys(defaults) as (keyof typeof defaults)[]).map(
                        (k, i) => (
                          <label key={k}>
                            <div className="between">
                              {["饱和度下限", "边缘阈值", "闭运算核宽度"][i]}
                              <b>{params[k]}</b>
                            </div>
                            <input
                              type="range"
                              value={params[k]}
                              min={[10, 5, 3][i]}
                              max={[240, 255, 51][i]}
                              step={i === 2 ? 2 : 1}
                              onChange={(e) =>
                                edit({ ...params, [k]: +e.target.value })
                              }
                            />
                          </label>
                        ),
                      )}
                      <div className="actions">
                        <button onClick={() => apply(defaults)}>
                          <RotateCcw />
                          恢复默认
                        </button>
                        <button className="primary" onClick={() => apply()}>
                          <Play />
                          应用参数
                        </button>
                      </div>
                      <p>
                        调参只更新当前预览，不覆盖历史记录。颜色与边缘分别从原图和灰度图提取。
                      </p>
                    </article>
                  )}
                </div>
                {queue.length > 1 && (
                  <article className="samples">
                    批量结果{" "}
                    {queue.map((r) => (
                      <button key={r.id} onClick={() => revisit(r.id!)}>
                        {r.name}
                      </button>
                    ))}
                  </article>
                )}
                <article className="process">
                  <div className="between">
                    <strong>
                      <SlidersHorizontal />
                      图像处理过程
                    </strong>
                    <button className="link" onClick={() => go(page ? 0 : 1)}>
                      {page ? "返回识别" : "进入实验室"}
                      <ChevronRight />
                    </button>
                  </div>
                  {stageStrip}
                </article>
                {page === 1 && (
                  <article>
                    <strong>参数应用后的读号结果</strong>
                    {results}
                  </article>
                )}
              </>
            )}
            {!obj && (
              <article>
                <p>{busy || "可上传照片或选择示例重新加载"}</p>
                <button onClick={() => demo("blue")}>加载示例</button>
              </article>
            )}
          </>
        )}
        {page === 2 && (
          <>
            {head(
              tabs[2],
              <button
                className="primary"
                disabled={!!busy}
                onClick={() =>
                  task("正在执行成对实验", async () =>
                    record(await api("experiment/" + mode, { method: "POST" })),
                  )
                }
              >
                <Play />
                运行实验
              </button>,
            )}
            <article>
              <strong>同图对照实验</strong>
              <p>
                使用已标注的合成单车、双车和无牌背景，比较两个定位器。匹配要求
                IoU 大于 0.7，噪声种子固定为 42。真实照片实验见课程报告。
              </p>
              <div className="samples">
                {["all", "brightness", "noise", "blur"].map((k) => (
                  <button
                    disabled={!!busy}
                    className={k === mode ? "active" : ""}
                    key={k}
                    onClick={() => {
                      change(k);
                      record([]);
                    }}
                  >
                    {modes[k]}
                  </button>
                ))}
              </div>
            </article>
            {trials.length > 0 && <Trials rows={trials} />}
          </>
        )}
        {page === 3 && (
          <>
            {head(
              tabs[3],
              <button
                disabled={!filtered.length}
                onClick={() => exportRows(filtered)}
              >
                <Download />
                导出筛选结果
              </button>,
            )}
            <article>
              <input
                placeholder="搜索车牌、文件名或日期"
                value={search}
                onChange={(e) => query(e.target.value)}
              />
              <p>上传识别后，原图和结果保存在本机。内置示例不会写入历史。</p>
              {filtered.map((r) => (
                <div className="history" key={r.id}>
                  <button className="link" onClick={() => revisit(r.id!)}>
                    {r.name}
                  </button>
                  <small>{r.created}</small>
                  {keys.map((k) => (
                    <span key={k}>
                      {labels[k]}　
                      {r[k].plates.map((p) => p.text || "未识别").join("、") ||
                        "—"}
                    </span>
                  ))}
                  <button
                    title="删除此记录"
                    onClick={() => {
                      if (confirm("删除这条记录和对应原图？"))
                        task("删除中", async () => {
                          await api("history/" + r.id, { method: "DELETE" });
                          await refresh();
                        });
                    }}
                  >
                    <Trash2 />
                  </button>
                </div>
              ))}
              {!filtered.length && <p>暂无匹配记录</p>}
            </article>
          </>
        )}
        {page === 4 && (
          <>
            {head(tabs[4])}
            <article>
              <strong>本机累计上传 {list.length} 张</strong>
              <p>
                根据已保存的识别历史计算。未标注的上传图片只能统计检测数量和耗时。
              </p>
              {keys.map((k) => {
                const plates = list.flatMap((r) => r[k].plates);
                return (
                  <section key={k} className={"route " + k}>
                    <strong>
                      <i />
                      {labels[k]} · {plates.length} 个候选框
                    </strong>
                    <p>
                      平均总耗时{" "}
                      {list.length
                        ? (
                            list.reduce((a, r) => a + r[k].ms, 0) / list.length
                          ).toFixed(1) + " ms"
                        : "—"}
                    </p>
                    {["蓝牌", "绿牌", "未知"].map((c) => (
                      <div className="barrow" key={c}>
                        {c}
                        <progress
                          value={plates.filter((p) => p.color === c).length}
                          max={plates.length || 1}
                        />
                        {plates.filter((p) => p.color === c).length}
                      </div>
                    ))}
                  </section>
                );
              })}
              <button onClick={() => go(3)}>
                查看历史记录
                <ArrowRight />
              </button>
            </article>
          </>
        )}
        <footer>
          <span>
            <i />
            本地运行 · CPU
          </span>
          <span>支持拖放或粘贴图片 · JPG / PNG / WebP · 每张 ≤ 12 MB</span>
        </footer>
      </main>
      {zoom && (
        <button className="overlay" onClick={() => expand("")}>
          <X />
          <img src={zoom} />
        </button>
      )}
      {(busy || msg) && (
        <div role="status" className="toast">
          {busy || msg}
        </div>
      )}
    </>
  );
}
function Trials({ rows }: { rows: Trial[] }) {
  const [metric, pick] = useState<"found" | "correct" | "ms">("found");
  const errors = rows.filter((r) => r.extra || r.correct < r.total);
  return (
    <article>
      <div className="between">
        <strong>实验统计</strong>
        <button
          onClick={() =>
            csv("实验明细", [
              Object.keys(rows[0]),
              ...rows.map((r) => Object.values(r)),
            ])
          }
        >
          <Download />
          导出明细
        </button>
      </div>
      <div className="samples">
        {(["found", "correct", "ms"] as const).map((k, i) => (
          <button
            key={k}
            className={metric === k ? "active" : ""}
            onClick={() => pick(k)}
          >
            {["定位召回率", "整牌正确率", "平均总耗时"][i]}
          </button>
        ))}
      </div>
      {rows
        .filter((r) => r.sample === "blue" && r.route === "cv")
        .map((r) => (
          <section key={r.mode + r.level}>
            <strong>
              {modes[r.mode]} {r.level || ""}
            </strong>
            {keys.map((k) => {
              const set = rows.filter(
                (v) =>
                  v.route === k && v.level === r.level && v.mode === r.mode,
              );
              const sum = (f: "found" | "correct" | "total" | "ms" | "extra") =>
                set.reduce((a, b) => a + b[f], 0);
              const val =
                metric === "ms"
                  ? sum("ms") / set.length
                  : (100 * sum(metric)) / sum("total");
              return (
                <div className={"barrow " + k} key={k}>
                  {labels[k]}
                  <progress
                    value={val}
                    max={
                      metric === "ms" ? Math.max(...rows.map((v) => v.ms)) : 100
                    }
                  />
                  {val.toFixed(1)}
                  {metric === "ms" ? " ms" : "%"} · 误检 {sum("extra")}
                </div>
              );
            })}
          </section>
        ))}
      <details>
        <summary>失败记录 {errors.length} 条</summary>
        {errors.map((r, i) => (
          <p key={i}>
            {samples[r.sample]} · {modes[r.mode]} {r.level} · {labels[r.route]}
            　漏检 {r.missed}　误检 {r.extra}　整牌正确 {r.correct}/{r.total}　
            {r.numbers}
          </p>
        ))}
      </details>
    </article>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
