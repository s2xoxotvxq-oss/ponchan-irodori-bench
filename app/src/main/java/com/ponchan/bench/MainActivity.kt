package com.ponchan.bench

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.app.Activity
import android.app.AlertDialog
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.security.MessageDigest
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.max
import kotlin.random.Random

/**
* Irodori-TTS v4.1-Small-MF (ONNX int8) speed benchmark for POCO F7.
*
* Runs the real per-sentence pipeline graphs with realistic dummy inputs:
* text_encoder x2 (text + caption) -> duration -> context_kv
* -> dit_step x4 (MeanFlow) -> dacvae_decode
* Shapes mirror infer_onnx.py for a short sentence:
* text_len=40, caption_len=48, spk_len=63 (10 s reference, cached voice),
* latent=175 frames = 7.0 s of 48 kHz audio (25 fps latent).
* speaker_encoder is skipped: in real use the voice condition is computed
* once and cached, and it measured ~40 ms on the VM CPU.
* Each execution provider gets 1 warmup run + 2 measured runs.
*
* QNN variant (v1.1): modes are QNN HTP (NPU), QNN GPU and plain CPU.
* v1 baseline on POCO F7: CPU RTF 1.629, XNNPACK RTF 1.491, NNAPI failed;
* dacvae_decode alone took ~9-10 s of the ~10.4-11.4 s total.
* QNN sessions disable CPU EP fallback so unsupported nodes fail loudly
* per graph instead of silently running on CPU; a failed graph is then
* re-run on CPU and recorded as a CPU substitute, keeping totals honest.
* Symbolic dims are fixed to the benchmark shapes (QNN EP does not
* support dynamic shapes). HTP sessions use the EP context binary cache
* so graph compile time lands in the warmup load time, not steady state.
*/
class MainActivity: Activity() {

private data class ModelFile(val name: String, val size: Long, val sha256: String)

private class TensorData(val shape: LongArray, val data: FloatArray)

private val models = listOf(
ModelFile(
"text_encoder_int8.onnx", 555_363_395L,
"1d1802b7ac4abbb8fac46a5086dab934f309020ec7cc6cf360099915943f6528"
),
ModelFile(
"duration.onnx", 87_172_678L,
"b807f0e9a3e86bce4fd4324db6da2ded1627f6af3ed155b918e249f2fde50809"
),
ModelFile(
"context_kv.onnx", 220_370_315L,
"e2a0851dab34612e1676a81316b6bc0de0ded6de27c78b8a740d6338c229adb3"
),
ModelFile(
"dit_step_int8.onnx", 319_814_013L,
"b1364a5fa2012ce6556f251533772c854059bee44bdb14e2500a0d5771e0fb9b"
),
ModelFile(
"dacvae_decode.onnx", 261_400_162L,
"48f55372b800130ce3f56895501fcb154bac486a9ac805da1c39ccd06e2d1e48"
)
)
private val baseUrl =
"https://huggingface.co/Ryoppi/Irodori-TTS-v4.1-Small-MF-ONNX-int8/resolve/main"

private val executor = Executors.newSingleThreadExecutor()
private val mainHandler = Handler(Looper.getMainLooper())

private lateinit var statusText: TextView
private lateinit var resultText: TextView
private lateinit var progressBar: ProgressBar
private lateinit var downloadButton: Button
private lateinit var benchButton: Button
private lateinit var copyButton: Button

@Volatile
private var busy = false

private val modelDir: File
get() = File(filesDir, "models").apply { mkdirs()}

override fun onCreate(savedInstanceState: Bundle?) {
super.onCreate(savedInstanceState)
window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

val root = LinearLayout(this).apply {
orientation = LinearLayout.VERTICAL
setPadding(48, 48, 48, 48)
}
fun label(text: String, size: Float) = TextView(this).apply {
this.text = text
textSize = size
layoutParams = LinearLayout.LayoutParams(
ViewGroup.LayoutParams.MATCH_PARENT,
ViewGroup.LayoutParams.WRAP_CONTENT
).apply { bottomMargin = 24}
}
fun bigButton(text: String) = Button(this).apply {
this.text = text
textSize = 20f
layoutParams = LinearLayout.LayoutParams(
ViewGroup.LayoutParams.MATCH_PARENT, 160
).apply { bottomMargin = 24}
}

root.addView(label("ポンちゃん速度測定 QNN版", 26f))
root.addView(
label(
"Irodori-TTSの音声合成をQualcomm QNN（NPU/GPU）で測ります。" +
"7秒の声を作る想定の測定です。", 16f
)
)
downloadButton = bigButton("1. モデルを取得する（約1.44GB）")
benchButton = bigButton("2. 測定を開始する")
copyButton = bigButton("3. 結果をコピーする")
progressBar = ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
max = 1000
progress = 0
layoutParams = LinearLayout.LayoutParams(
ViewGroup.LayoutParams.MATCH_PARENT, 48
).apply { bottomMargin = 24}
}
statusText = label("", 16f)
resultText = label("", 14f).apply { setTextIsSelectable(true)}

root.addView(downloadButton)
root.addView(benchButton)
root.addView(copyButton)
root.addView(progressBar)
root.addView(statusText)
root.addView(resultText)
setContentView(ScrollView(this).apply { addView(root)})

downloadButton.setOnClickListener { confirmDownload()}
benchButton.setOnClickListener { startBenchmark()}
copyButton.setOnClickListener { copyResult()}
refreshState()
}

private fun modelsReady(): Boolean =
models.all { val f = File(modelDir, it.name); f.exists() && f.length() == it.size}

private fun refreshState() {
val ready = modelsReady()
downloadButton.isEnabled =!busy
benchButton.isEnabled =!busy && ready
copyButton.isEnabled = resultText.text.isNotEmpty()
if (!busy) {
statusText.text = if (ready) {
"モデルの準備ができています。「2. 測定を開始する」を押してください。"
} else {
"まず「1. モデルを取得する」を押してください。Wi-Fiでの取得をおすすめします。"
}
}
}

private fun setStatus(text: String, progressPermille: Int? = null) {
mainHandler.post {
statusText.text = text
if (progressPermille!= null) progressBar.progress = progressPermille
}
}

// ---------- model download (resumable, SHA-256 verified) ----------

private fun isOnWifi(): Boolean {
val cm = getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
val caps = cm.getNetworkCapabilities(cm.activeNetwork)?: return false
return caps.hasTransport(NetworkCapabilities.TRANSPORT_WIFI)
}

private fun confirmDownload() {
if (busy) return
val totalGb = models.sumOf { it.size} / 1e9
val freeGb = modelDir.usableSpace / 1e9
val msg = StringBuilder()
msg.append(String.format(Locale.US, "約%.2fGBをダウンロードします。", totalGb))
msg.append(String.format(Locale.US, "空き容量は約%.1fGBです。", freeGb))
if (!isOnWifi()) msg.append("今はWi-Fiにつながっていないようです。通信量に注意してください。")
AlertDialog.Builder(this)
.setTitle("モデル取得の確認")
.setMessage(msg.toString())
.setPositiveButton("取得する") { _, _ -> startDownload()}
.setNegativeButton("やめる", null)
.show()
}

private fun startDownload() {
busy = true
refreshState()
executor.execute {
try {
val totalBytes = models.sumOf { it.size}
var doneBytes = 0L
for (model in models) {
val dest = File(modelDir, model.name)
if (dest.exists() && dest.length() == model.size) {
doneBytes += model.size
continue
}
downloadOne(model) { got ->
val pct = (doneBytes + got) * 1000 / totalBytes
setStatus(
"取得中: ${model.name}\n" +
"${(doneBytes + got) / 1_000_000}MB / ${totalBytes / 1_000_000}MB",
pct.toInt()
)
}
doneBytes += model.size
}
setStatus("モデルの取得が終わりました。", 1000)
} catch (e: Exception) {
setStatus(
"取得に失敗しました。もう一度「1」を押すと続きから再開します。\n${e.message}",
0
)
} finally {
busy = false
mainHandler.post { refreshState()}
}
}
}

private fun downloadOne(model: ModelFile, onProgress: (Long) -> Unit) {
val dest = File(modelDir, model.name)
val part = File(modelDir, model.name + ".part")
var attempt = 0
while (true) {
attempt++
try {
val existing = if (part.exists()) part.length() else 0L
val conn = URL("$baseUrl/${model.name}").openConnection() as HttpURLConnection
conn.connectTimeout = 30_000
conn.readTimeout = 60_000
if (existing > 0) conn.setRequestProperty("Range", "bytes=$existing-")
conn.connect()
val append = existing > 0 && conn.responseCode == 206
if (conn.responseCode!= 200 && conn.responseCode!= 206) {
throw RuntimeException("HTTP ${conn.responseCode}")
}
var got = if (append) existing else 0L
conn.inputStream.use { input ->
FileOutputStream(part, append).use { out ->
val buf = ByteArray(256 * 1024)
while (true) {
val n = input.read(buf)
if (n < 0) break
out.write(buf, 0, n)
got += n
onProgress(got)
}
}
}
if (part.length()!= model.size) {
throw RuntimeException("サイズが合いません: ${part.length()} / ${model.size}")
}
val sha = sha256(part)
if (sha!= model.sha256) {
part.delete()
throw RuntimeException("ファイルの確認に失敗しました。もう一度取得してください。")
}
if (dest.exists()) dest.delete()
if (!part.renameTo(dest)) throw RuntimeException("保存に失敗しました")
return
} catch (e: Exception) {
if (attempt >= 3) throw e
Thread.sleep(3000)
}
}
}

private fun sha256(file: File): String {
val digest = MessageDigest.getInstance("SHA-256")
file.inputStream().use { input ->
val buf = ByteArray(1024 * 1024)
while (true) {
val n = input.read(buf)
if (n < 0) break
digest.update(buf, 0, n)
}
}
return digest.digest().joinToString("") { "%02x".format(it)}
}

// ---------- benchmark ----------

private enum class Ep(val label: String) {
QNN_HTP("QNN-HTP（NPU）"), QNN_GPU("QNN-GPU"), CPU("CPU")
}

private fun startBenchmark() {
if (busy ||!modelsReady()) return
busy = true
resultText.text = ""
refreshState()
executor.execute {
val report = StringBuilder()
report.appendLine("『ポンちゃん速度測定 結果 QNN版』")
report.appendLine("端末: ${Build.MANUFACTURER} ${Build.MODEL} (${Build.DEVICE})")
report.appendLine("Android: ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})")
report.appendLine("CPUコア数: ${Runtime.getRuntime().availableProcessors()}")
report.appendLine("想定: 7.0秒の音声（text40 / caption48 / 話者63 / latent175 / dit 4ステップ）")
report.appendLine("各方式: 予行1回 + 測定2回（グラフごとに速い方を採用）")
report.appendLine("v1基準: CPU RTF 1.629 / XNNPACK RTF 1.491 / NNAPI 失敗")
try {
// QNN HTP loads DSP skel libraries via FastRPC; point it at the
// extracted native libs (legacy packaging) plus vendor locations.
try {
val nativeDir = applicationInfo.nativeLibraryDir
android.system.Os.setenv(
"ADSP_LIBRARY_PATH",
"$nativeDir;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp",
true
)
} catch (t: Throwable) {
report.appendLine("ADSP_LIBRARY_PATH設定に失敗: ${t.message}")
}
val env = OrtEnvironment.getEnvironment()
for ((index, ep) in Ep.values().withIndex()) {
if (index > 0) {
setStatus("端末を少し休ませています…")
Thread.sleep(3000)
}
report.appendLine()
report.appendLine("【${ep.label}】")
try {
val runs = mutableListOf<Map<String, Long>>()
var loadMs: Map<String, Long> = emptyMap()
val failures = linkedSetOf<String>()
for (runIdx in 0..2) {
val label = if (runIdx == 0) "予行" else "測定$runIdx"
setStatus("${ep.label} で${label}中です。初回はコンパイルで数分かかることがあります。")
val (timings, loads, fails) = runPipeline(env, ep) { stage ->
setStatus("${ep.label} ${label}: $stage")
}
failures.addAll(fails)
if (runIdx == 0) loadMs = loads else runs.add(timings)
}
val best = runs[0].keys.associateWith { k ->
runs.minOf { it[k]?: Long.MAX_VALUE}
}
var total = 0L
for ((stage, ms) in best) {
report.appendLine("$stage: ${ms}ms")
total += ms
}
report.appendLine("合計(推定合成時間): ${total}ms")
report.appendLine(
String.format(Locale.US, "RTF: %.3f", total / 7000.0)
)
report.appendLine(
"モデル読み込み・コンパイル(予行時、合計に含めず): " +
loadMs.entries.joinToString(", ") { "${it.key} ${it.value}ms"}
)
if (failures.isEmpty()) {
report.appendLine("失敗・CPU代替: なし")
} else {
failures.forEach { report.appendLine("失敗・CPU代替: $it") }
}
} catch (t: Throwable) {
report.appendLine("失敗: ${t.javaClass.simpleName}: ${t.message}")
}
mainHandler.post { resultText.text = report.toString()}
}
report.appendLine()
report.appendLine("RTFは1未満で実時間より速い、0.1前後でここねさんのiPhone実測と同等です。")
setStatus("測定が終わりました。「3. 結果をコピーする」でコピーして、チャットに貼ってください。", 1000)
} catch (t: Throwable) {
report.appendLine("測定全体が失敗しました: ${t.message}")
setStatus("測定に失敗しました。結果欄をコピーして送ってください。", 0)
} finally {
mainHandler.post {
resultText.text = report.toString()
busy = false
refreshState()
}
}
}
}

private val qnnCtxDir: File
get() = File(filesDir, "qnn_ctx").apply { mkdirs() }

/**
* EP context cache file for one graph + fixed shapes in HTP mode.
* text_encoder runs at two lengths (40 and 48), so shapes are in the key.
*/
private fun ctxFile(fileName: String, dimOverrides: Map<String, Long>): File {
val key = dimOverrides.entries.sortedBy { it.key }
.joinToString("_") { "${it.key}${it.value}" }
return File(
qnnCtxDir,
fileName.removeSuffix(".onnx") + "_" + key + "_htp_ctx.onnx"
)
}

private fun sessionOptions(
ep: Ep,
fileName: String,
dimOverrides: Map<String, Long>
): OrtSession.SessionOptions {
val threads = max(4, Runtime.getRuntime().availableProcessors() / 2)
return OrtSession.SessionOptions().apply {
setIntraOpNumThreads(threads)
setInterOpNumThreads(1)
setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
// QNN EP does not support dynamic shapes; fix symbolic dims.
for ((name, value) in dimOverrides) setSymbolicDimensionValue(name, value)
when (ep) {
Ep.CPU -> Unit
Ep.QNN_HTP, Ep.QNN_GPU -> {
// Fail loudly instead of silently falling back to CPU EP;
// the caller re-runs that graph on CPU and records it.
addConfigEntry("session.disable_cpu_ep_fallback", "1")
val opts = mutableMapOf(
"backend_type" to if (ep == Ep.QNN_HTP) "htp" else "gpu"
)
if (ep == Ep.QNN_HTP) {
opts["htp_performance_mode"] = "sustained_high_performance"
// fp32 graphs (dacvae_decode etc.) run at fp16 on HTP.
opts["enable_htp_fp16_precision"] = "1"
// Keep graph I/O quantization inside QNN; with CPU fallback
// disabled, offloading it to CPU EP would fail the session.
opts["offload_graph_io_quantization"] = "0"
if (!ctxFile(fileName, dimOverrides).exists()) {
// First HTP session for this graph dumps a context binary
// (embedded) that later sessions load directly.
addConfigEntry("ep.context_enable", "1")
addConfigEntry("ep.context_embed_mode", "1")
addConfigEntry("ep.context_file_path", ctxFile(fileName, dimOverrides).absolutePath)
}
}
addQnn(opts)
}
}
}
}

/**
* Runs one graph in the requested mode. If a QNN graph fails (session
* creation with CPU fallback disabled, or run), records the failure and
* re-runs the same graph on CPU so the pipeline can continue; the stage
* time then honestly includes the CPU substitute.
*/
private fun runGraph(
env: OrtEnvironment,
ep: Ep,
fileName: String,
inputs: Map<String, Any>,
stageLabel: String,
timings: MutableMap<String, Long>,
loads: MutableMap<String, Long>,
failures: MutableSet<String>,
dimOverrides: Map<String, Long>,
onStage: (String) -> Unit
): Map<String, TensorData> {
if (ep == Ep.CPU) {
return runGraphOnce(env, ep, fileName, inputs, stageLabel, timings, loads, dimOverrides, onStage)
}
return try {
runGraphOnce(env, ep, fileName, inputs, stageLabel, timings, loads, dimOverrides, onStage)
} catch (t: Throwable) {
failures.add(
"$stageLabel は${ep.label}で失敗しCPU代替: " +
"${t.javaClass.simpleName}: ${t.message?.take(300)}"
)
// A failed HTP compile may leave a broken context cache behind.
if (ep == Ep.QNN_HTP) ctxFile(fileName, dimOverrides).delete()
runGraphOnce(env, Ep.CPU, fileName, inputs, stageLabel, timings, loads, dimOverrides, onStage)
}
}

private fun runGraphOnce(
env: OrtEnvironment,
ep: Ep,
fileName: String,
inputs: Map<String, Any>,
stageLabel: String,
timings: MutableMap<String, Long>,
loads: MutableMap<String, Long>,
dimOverrides: Map<String, Long>,
onStage: (String) -> Unit
): Map<String, TensorData> {
onStage(stageLabel)
val options = sessionOptions(ep, fileName, dimOverrides)
val modelPath = if (ep == Ep.QNN_HTP && ctxFile(fileName, dimOverrides).exists()) {
ctxFile(fileName, dimOverrides).absolutePath
} else {
File(modelDir, fileName).absolutePath
}
val loadStart = System.nanoTime()
val session = env.createSession(modelPath, options)
loads[fileName] = (System.nanoTime() - loadStart) / 1_000_000
try {
val tensors = mutableMapOf<String, OnnxTensor>()
try {
for ((name, value) in inputs) {
tensors[name] = when (value) {
is TensorData -> OnnxTensor.createTensor(
env, FloatBuffer.wrap(value.data), value.shape
)
is Pair<*, *> -> {
@Suppress("UNCHECKED_CAST")
val p = value as Pair<LongArray, LongArray>
OnnxTensor.createTensor(env, LongBuffer.wrap(p.second), p.first)
}
else -> throw IllegalArgumentException(name)
}
}
val runStart = System.nanoTime()
val result = session.run(tensors)
timings[stageLabel] = (System.nanoTime() - runStart) / 1_000_000
val outputs = mutableMapOf<String, TensorData>()
result.use {
for (name in session.outputNames) {
val tensor = result.get(name).get() as OnnxTensor
val buf = tensor.floatBuffer.duplicate()
val data = FloatArray(buf.remaining())
buf.get(data)
outputs[name] = TensorData(tensor.info.shape, data)
}
}
return outputs
} finally {
tensors.values.forEach { it.close()}
}
} finally {
session.close()
options.close()
}
}

private fun dummy(shape: LongArray, scale: Float, rng: Random): TensorData {
val count = shape.fold(1L) { a, b -> a * b}.toInt()
return TensorData(shape, FloatArray(count) { (rng.nextFloat() - 0.5f) * 2f * scale})
}

private fun ones(shape: LongArray): TensorData {
val count = shape.fold(1L) { a, b -> a * b}.toInt()
return TensorData(shape, FloatArray(count) { 1f})
}

/**
* One full per-sentence pipeline.
* Returns (stage timings, load timings, per-graph failure notes).
*/
private fun runPipeline(
env: OrtEnvironment,
ep: Ep,
onStage: (String) -> Unit
): Triple<Map<String, Long>, Map<String, Long>, Set<String>> {
val timings = linkedMapOf<String, Long>()
val loads = linkedMapOf<String, Long>()
val failures = linkedSetOf<String>()
val rng = Random(42)
val textLen = 40L
val captionLen = 48L
val spkLen = 63L
val latentSteps = 175L
// Symbolic dim names in the graphs, fixed for QNN EP.
fun dims(textLenOverride: Long = textLen) = mapOf(
"batch" to 1L,
"text_len" to textLenOverride,
"caption_len" to captionLen,
"spk_len" to spkLen,
"seq" to latentSteps,
"time" to latentSteps
)

fun ids(len: Long): Pair<LongArray, LongArray> =
longArrayOf(1, len) to LongArray(len.toInt()) { rng.nextLong(0, 102400)}

val textOut = runGraph(
env, ep, "text_encoder_int8.onnx",
mapOf("input_ids" to ids(textLen), "mask" to ones(longArrayOf(1, textLen))),
"text_encoder(本文)", timings, loads, failures, dims(), onStage
)
val textState = textOut.getValue("text_state")
val captionOut = runGraph(
env, ep, "text_encoder_int8.onnx",
mapOf("input_ids" to ids(captionLen), "mask" to ones(longArrayOf(1, captionLen))),
"text_encoder(声の指定)", timings, loads, failures, dims(captionLen), onStage
)
val captionState = captionOut.getValue("caption_state")
// Cached voice condition in real use; dummy with the real shape.
val speakerState = dummy(longArrayOf(1, spkLen, 768), 0.1f, rng)

runGraph(
env, ep, "duration.onnx",
mapOf(
"text_state" to textState,
"text_mask" to ones(longArrayOf(1, textLen)),
"speaker_state" to speakerState,
"has_speaker" to ones(longArrayOf(1)),
"caption_state" to captionState,
"caption_mask" to ones(longArrayOf(1, captionLen)),
"has_caption" to ones(longArrayOf(1))
),
"duration", timings, loads, failures, dims(), onStage
)
val kv = runGraph(
env, ep, "context_kv.onnx",
mapOf(
"text_state" to textState,
"speaker_state" to speakerState,
"caption_state" to captionState
),
"context_kv", timings, loads, failures, dims(), onStage
)

// MeanFlow sampling: dit_step x4, x updated like the real pipeline.
var x = dummy(longArrayOf(1, latentSteps, 32), 1f, rng)
val ditInputs = mutableMapOf<String, Any>(
"text_mask" to ones(longArrayOf(1, textLen)),
"speaker_mask" to ones(longArrayOf(1, spkLen)),
"caption_mask" to ones(longArrayOf(1, captionLen)),
"speaker_kv_scales" to ones(longArrayOf(12))
)
ditInputs.putAll(kv)
val schedule = floatArrayOf(1f, 0.75f, 0.5f, 0.25f, 0f)
var ditTotal = 0L
for (step in 0 until 4) {
val stepTimings = mutableMapOf<String, Long>()
val inputs = HashMap(ditInputs)
inputs["x_t"] = x
inputs["t"] = TensorData(longArrayOf(1), floatArrayOf(schedule[step]))
inputs["delta_t"] = TensorData(
longArrayOf(1), floatArrayOf(schedule[step] - schedule[step + 1])
)
val out = runGraph(
env, ep, "dit_step_int8.onnx", inputs,
"dit_step ${step + 1}/4", stepTimings, loads, failures, dims(), onStage
)
ditTotal += stepTimings.values.first()
val v = out.getValue("v_pred")
val dt = schedule[step + 1] - schedule[step]
val next = FloatArray(x.data.size) { i -> x.data[i] + v.data[i] * dt}
x = TensorData(x.shape, next)
}
timings["dit_step x4"] = ditTotal

runGraph(
env, ep, "dacvae_decode.onnx",
mapOf("latent" to x),
"dacvae_decode", timings, loads, failures, dims(), onStage
)
return Triple(timings, loads, failures)
}

private fun copyResult() {
val text = resultText.text.toString()
if (text.isEmpty()) return
val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
cm.setPrimaryClip(ClipData.newPlainText("ponchan-bench", text))
Toast.makeText(this, "結果をコピーしました。チャットに貼ってください。", Toast.LENGTH_LONG).show()
}
}
