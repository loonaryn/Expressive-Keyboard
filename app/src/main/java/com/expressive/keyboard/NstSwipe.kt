package com.expressive.keyboard

import android.content.Context
import android.os.SystemClock
import android.util.Log
import androidx.compose.ui.geometry.Offset
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch
import org.json.JSONObject
import org.pytorch.executorch.EValue
import org.pytorch.executorch.Module
import org.pytorch.executorch.Tensor
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.PriorityQueue
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.ln
import kotlin.math.pow
import kotlin.math.roundToInt

// ============================================================================
// Русский свайп-декодер (нейросеть, обученная на русских свайпах).
//
// Адаптация библиотеки proshian/neural-swipe-keyboard-android (MIT):
//   Transformer encoder-decoder (ExecuTorch, XNNPACK, ~4.5 МБ) + beam search
//   по словарю из ~506 тыс. русских словоформ.
//
// Отличия от апстрима:
//   * компактный CSR-трий (assets/swipe_nst/trie_ru.bin, ~9 МБ) вместо
//     170 МБ Java-объекта, собирается tools/swipe/build_trie.py;
//   * геометрия свайпа пересчитывается из раскладки Expressive Keyboard в
//     координаты обучающей раскладки 1080×667 (совпадают все 31 буквы);
//   * вместо 500k-словаря апстрима в трий добавлены частотные слова из
//     встроенного русского словаря Expressive.
//
// Используется только для русского языка; для остальных всё как раньше
// (NeuralSwipeDecoder / GlideDecoder).
// ============================================================================

internal object NstSwipeEngine {
    private const val TAG = "NstSwipe"
    private const val DIR = "swipe_nst"
    private const val MODEL_ASSET = "$DIR/ru_default.pte"
    private const val LAYOUT_ASSET = "$DIR/layout_ru.json"
    private const val WORD_TOK_ASSET = "$DIR/word_ru.json"
    private const val KB_TOK_ASSET = "$DIR/keyboard_ru.json"
    private const val TRIE_ASSET = "$DIR/trie_ru.bin"
    internal const val MAX_POINTS = 280
    internal const val MAX_STEPS = 35
    internal const val BEAM_WIDTH = 6
    private const val CONTEXT_WEIGHT = 0.15f

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val loading = AtomicBoolean(false)
    private val decodeLock = Any()

    @Volatile private var engine: Engine? = null

    fun isReady(): Boolean = engine != null

    /** Фоновая загрузка модели. Безопасно вызывать много раз. */
    fun ensureLoaded(context: Context) {
        if (engine != null || !loading.compareAndSet(false, true)) return
        val app = context.applicationContext
        scope.launch {
            try {
                val started = SystemClock.elapsedRealtime()
                val modelFile = copyModel(app)
                val module = Module.load(modelFile.absolutePath)
                    ?: throw IllegalStateException("Module.load returned null")
                val wordTok = WordTokenizer.load(app, WORD_TOK_ASSET)
                val layout = ModelLayout.load(app, LAYOUT_ASSET)
                val nearest = NearestKeyMap.load(app, KB_TOK_ASSET, LAYOUT_ASSET, layout)
                val trie = CompactTrie.load(app, TRIE_ASSET)
                engine = Engine(module, wordTok, layout, nearest, trie)
                Log.i(TAG, "Russian neural swipe loaded in ${SystemClock.elapsedRealtime() - started} ms")
            } catch (t: Throwable) {
                Log.w(TAG, "Russian neural swipe unavailable, falling back: ${t.message}", t)
                loading.set(false)
            }
        }
    }

    /**
     * Декодирует свайп. Возвращает null, если движок ещё не готов или свайп
     * слишком короткий/геометрия не распознана — тогда вызывающий использует
     * старый декодер.
     */
    fun decode(
        path: List<Offset>,
        timesMs: List<Double>?,
        keys: Map<Char, Offset>,
        keyWidth: Float,
        limit: Int = 3,
        context: ((String) -> Float)? = null
    ): List<String>? {
        val e = engine ?: return null
        val trace = buildTrace(path, timesMs, keys, keyWidth, e.layout) ?: return null
        return try {
            synchronized(decodeLock) {
                val candidates = e.decode(trace.first, trace.second, trace.third)
                if (candidates.isEmpty()) return null
                val ctx = context
                val ranked = if (ctx == null) candidates else candidates.map { (w, s) ->
                    w to (s - CONTEXT_WEIGHT * ctx(w).coerceIn(0f, 4f))
                }.sortedBy { it.second }
                ranked.map { it.first }.distinct().take(limit)
            }
        } catch (t: Throwable) {
            Log.w(TAG, "decode failed: ${t.message}")
            null
        }
    }

    private fun copyModel(app: Context): File {
        val file = File(app.filesDir, MODEL_ASSET)
        file.parentFile?.mkdirs()
        val assetSize = runCatching { app.assets.openFd(MODEL_ASSET).use { it.length } }.getOrNull()
        if (assetSize != null && file.exists() && file.length() == assetSize) return file
        val tmp = File(file.parentFile, "${file.name}.tmp")
        app.assets.open(MODEL_ASSET).use { input ->
            FileOutputStream(tmp).use { output -> input.copyTo(output) }
        }
        if (file.exists()) file.delete()
        if (!tmp.renameTo(file)) {
            tmp.copyTo(file, overwrite = true)
            tmp.delete()
        }
        return file
    }
}

// ============================================================================
// Траектория: перевод координат Expressive Keyboard → сетка модели 1080×667
// ============================================================================

private class GeometryMapper(
    actualKeys: Map<Char, Offset>,
    keyWidth: Float,
    private val layout: ModelLayout
) {
    private class RowMap(
        val actualY: Float,
        val modelY: Float,
        val xs: FloatArray,
        val mxs: FloatArray
    ) {
        fun mapX(x: Float): Float = piecewise(x, xs, mxs)
    }

    private val rows: List<RowMap>

    init {
        val keys = ArrayList<Pair<Char, Offset>>()
        for ((ch, p) in actualKeys) {
            val c = ch.lowercaseChar()
            if (c in 'а'..'я' || c == 'ё') keys.add(c to p)
        }
        // Группируем реальные клавиши по рядам (по y-центру).
        keys.sortBy { it.second.y }
        val actualRows = ArrayList<MutableList<Pair<Char, Offset>>>()
        var lastRowY = Float.NaN
        val rowTol = keyWidth * 0.5f
        for (kp in keys) {
            if (actualRows.isEmpty() || kotlin.math.abs(kp.second.y - lastRowY) > rowTol) {
                actualRows.add(ArrayList<Pair<Char, Offset>>().also { it.add(kp) })
                lastRowY = kp.second.y
            } else {
                actualRows.last().add(kp)
            }
        }
        // Модель знает 3 ряда (11 + 11 + 9 букв). Сопоставляем ряды по подписям.
        val modelRows = layout.rows
        val usedModel = BooleanArray(modelRows.size)
        val result = ArrayList<RowMap>()
        for (ar in actualRows) {
            val actualLabels = ar.map { it.first }.toSet()
            var bestIdx = -1
            var bestOverlap = 0
            var bestDist = Float.MAX_VALUE
            val meanY = ar.map { it.second.y }.average().toFloat()
            for (mi in modelRows.indices) {
                if (usedModel[mi]) continue
                val overlap = modelRows[mi].count { it.first in actualLabels }
                val dist = kotlin.math.abs(modelRows[mi].first().second.y - meanY)
                if (overlap > bestOverlap || (overlap == bestOverlap && overlap > 0 && dist < bestDist)) {
                    bestIdx = mi; bestOverlap = overlap; bestDist = dist
                }
            }
            if (bestIdx < 0 || bestOverlap < 2) continue
            usedModel[bestIdx] = true
            val modelByChar = modelRows[bestIdx].associate { it.first to it.second }
            val matched = ar.filter { it.first in modelByChar }
                .map { it.second.x to modelByChar.getValue(it.first).x }
                .sortedBy { it.first }
            if (matched.size < 2) continue
            val modelMeanY = modelRows[bestIdx].map { it.second.y }.average().toFloat()
            result.add(RowMap(
                meanY, modelMeanY,
                FloatArray(matched.size) { matched[it].first },
                FloatArray(matched.size) { matched[it].second }
            ))
        }
        // Ряды должны идти сверху вниз.
        rows = result.sortedBy { it.actualY }
    }

    fun isUsable(): Boolean = rows.size >= 2 && rows.sumOf { it.xs.size } >= 12

    fun map(p: Offset): Pair<Int, Int> {
        val y = p.y
        val mappedY: Float
        val mappedX: Float
        if (y <= rows.first().actualY) {
            val a = rows[0]; val b = rows[1]
            val slope = (b.modelY - a.modelY) / (b.actualY - a.actualY)
            mappedY = a.modelY + (y - a.actualY) * slope
            mappedX = a.mapX(p.x)
        } else if (y >= rows.last().actualY) {
            val a = rows[rows.size - 2]; val b = rows.last()
            val slope = (b.modelY - a.modelY) / (b.actualY - a.actualY)
            mappedY = b.modelY + (y - b.actualY) * slope
            mappedX = b.mapX(p.x)
        } else {
            var idx = 0
            for (i in 0 until rows.size - 1) {
                if (y >= rows[i].actualY && y <= rows[i + 1].actualY) { idx = i; break }
            }
            val a = rows[idx]; val b = rows[idx + 1]
            val t = ((y - a.actualY) / (b.actualY - a.actualY)).coerceIn(0f, 1f)
            mappedY = a.modelY + (b.modelY - a.modelY) * t
            mappedX = a.mapX(p.x) * (1f - t) + b.mapX(p.x) * t
        }
        val gx = mappedX.roundToInt().coerceIn(0, layout.width - 1)
        val gy = mappedY.roundToInt().coerceIn(0, layout.height - 1)
        return gx to gy
    }
}

/** Кусочно-линейная функция по точкам (xs[i] → ys[i]) с линейной экстраполяцией по краям. */
private fun piecewise(x: Float, xs: FloatArray, ys: FloatArray): Float {
    val n = xs.size
    if (n == 1) return ys[0] + (x - xs[0])
    if (x <= xs[0]) {
        val slope = (ys[1] - ys[0]) / (xs[1] - xs[0])
        return ys[0] + (x - xs[0]) * slope
    }
    if (x >= xs[n - 1]) {
        val slope = (ys[n - 1] - ys[n - 2]) / (xs[n - 1] - xs[n - 2])
        return ys[n - 1] + (x - xs[n - 1]) * slope
    }
    var lo = 0
    var hi = n - 1
    while (hi - lo > 1) {
        val mid = (lo + hi) ushr 1
        if (xs[mid] <= x) lo = mid else hi = mid
    }
    val t = (x - xs[lo]) / (xs[hi] - xs[lo])
    return ys[lo] + (ys[hi] - ys[lo]) * t
}

private fun buildTrace(
    path: List<Offset>,
    timesMs: List<Double>?,
    keys: Map<Char, Offset>,
    keyWidth: Float,
    layout: ModelLayout
): Triple<IntArray, IntArray, IntArray>? {
    if (path.size < 3 || keyWidth <= 0f) return null
    val mapper = GeometryMapper(keys, keyWidth, layout)
    if (!mapper.isUsable()) return null
    val t0 = timesMs?.firstOrNull()
    val xs = ArrayList<Int>(path.size)
    val ys = ArrayList<Int>(path.size)
    val ts = ArrayList<Int>(path.size)
    var lastT = Int.MIN_VALUE
    var lastX = -1
    var lastY = -1
    for (i in path.indices) {
        val (gx, gy) = mapper.map(path[i])
        val rawT = timeAt(timesMs, i, t0)
        var ti = if (t0 != null) (rawT - t0).roundToInt() else (i * 16)
        if (ti < 0) ti = 0
        if (xs.isNotEmpty() && ti <= lastT) ti = lastT + 1
        if (xs.isNotEmpty() && gx == lastX && gy == lastY && ti == lastT) continue
        xs.add(gx); ys.add(gy); ts.add(ti)
        lastT = ti; lastX = gx; lastY = gy
    }
    if (xs.size < 3) return null
    if (xs.size <= NstSwipeEngine.MAX_POINTS) {
        return Triple(xs.toIntArray(), ys.toIntArray(), ts.toIntArray())
    }
    // Модель обучена на последовательностях до ~299 точек — равномерно прореживаем.
    val n = xs.size
    val m = NstSwipeEngine.MAX_POINTS
    val ox = IntArray(m); val oy = IntArray(m); val ot = IntArray(m)
    var prevIdx = -1
    var out = 0
    for (k in 0 until m) {
        val idx = (k.toLong() * (n - 1) / (m - 1)).toInt()
        if (idx == prevIdx) continue
        ox[out] = xs[idx]; oy[out] = ys[idx]; ot[out] = ts[idx]
        out++; prevIdx = idx
    }
    return if (out >= 3) Triple(ox.copyOf(out), oy.copyOf(out), ot.copyOf(out)) else null
}

private fun timeAt(times: List<Double>?, i: Int, t0: Double?): Double {
    if (times == null) return i * 16.0
    if (i < times.size) return times[i]
    // На всякий случай: если временных меток меньше, чем точек.
    val base = t0 ?: 0.0
    return base + i * 16.0
}

// ============================================================================
// Разбор ассетов модели
// ============================================================================

private class WordTokenizer(
    private val idToToken: Map<Int, String>,
    val tokenToId: Map<String, Int>
) {
    val sosTokenId: Int = tokenToId["<sos>"] ?: error("<sos> missing")
    val eosTokenId: Int = tokenToId["<eos>"] ?: error("<eos> missing")

    fun detokenize(ids: IntArray): String {
        val sb = StringBuilder(ids.size)
        for (id in ids) {
            if (id == sosTokenId || id == eosTokenId) continue
            val s = idToToken[id] ?: continue
            if (s == "<pad>" || s == "<unk>") continue
            sb.append(s)
        }
        return sb.toString()
    }

    companion object {
        fun load(context: Context, path: String): WordTokenizer {
            val map = readIdToToken(context, path)
            return WordTokenizer(map, map.entries.associate { (k, v) -> v to k })
        }
    }
}

private class KeyboardTokenizer(val idToToken: Map<Int, String>) {
    val tokenToId: Map<String, Int> = idToToken.entries.associate { (k, v) -> v to k }

    companion object {
        fun load(context: Context, path: String): KeyboardTokenizer =
            KeyboardTokenizer(readIdToToken(context, path))
    }
}

private fun readIdToToken(context: Context, path: String): Map<Int, String> {
    val text = context.assets.open(path).use { it.reader(Charsets.UTF_8).readText() }
    val obj = JSONObject(text).getJSONObject("idToToken")
    val out = HashMap<Int, String>()
    val it = obj.keys()
    while (it.hasNext()) {
        val k = it.next()
        out[k.toInt()] = obj.getString(k)
    }
    return out
}

private class ModelLayout(
    val width: Int,
    val height: Int,
    /** Буквенные клавиши: подпись → центр в координатах модели. */
    val keys: Map<Char, Offset>,
    val rows: List<List<Pair<Char, Offset>>>
) {
    companion object {
        fun load(context: Context, path: String): ModelLayout {
            val text = context.assets.open(path).use { it.reader(Charsets.UTF_8).readText() }
            val root = JSONObject(text)
            val width = root.getInt("width")
            val height = root.getInt("height")
            val arr = root.getJSONArray("keys")
            val keys = LinkedHashMap<Char, Offset>()
            for (i in 0 until arr.length()) {
                val o = arr.getJSONObject(i)
                if (!o.has("label")) continue
                val label = o.getString("label")
                if (label.length != 1) continue
                val c = label[0]
                if (!c.isLetter()) continue
                val hb = o.getJSONObject("hitbox")
                val cx = hb.getInt("x") + hb.getInt("w") / 2f
                val cy = hb.getInt("y") + hb.getInt("h") / 2f
                keys[c.lowercaseChar()] = Offset(cx, cy)
            }
            // Ряды — по y-центру с допуском.
            val grouped = keys.entries.groupBy { (it.value.y / 20f).roundToInt() }
            val rows = grouped.values
                .map { list -> list.map { it.key to it.value }.sortedBy { it.second.x } }
                .sortedBy { it.first().second.y }
            return ModelLayout(width, height, keys, rows)
        }
    }
}

private class NearestKeyMap(
    private val width: Int,
    private val height: Int,
    private val lookup: IntArray
) {
    fun nearest(x: Int, y: Int): Int = lookup[y * width + x]

    companion object {
        fun load(context: Context, kbTokPath: String, layoutPath: String, layout: ModelLayout): NearestKeyMap {
            val tok = KeyboardTokenizer.load(context, kbTokPath)
            val text = context.assets.open(layoutPath).use { it.reader(Charsets.UTF_8).readText() }
            val arr = JSONObject(text).getJSONArray("keys")
            val w = layout.width
            val h = layout.height
            val lookup = IntArray(w * h) { -1 }
            val centers = ArrayList<Triple<Int, Float, Float>>()
            // центры клавиш, разрешённых токенизатором клавиатуры
            for (i in 0 until arr.length()) {
                val o = arr.getJSONObject(i)
                if (!o.has("label")) continue
                val label = o.getString("label")
                val token = tok.tokenToId[label] ?: continue
                val hb = o.getJSONObject("hitbox")
                val x0 = hb.getInt("x").coerceIn(0, w)
                val y0 = hb.getInt("y").coerceIn(0, h)
                val x1 = (hb.getInt("x") + hb.getInt("w")).coerceIn(0, w)
                val y1 = (hb.getInt("y") + hb.getInt("h")).coerceIn(0, h)
                for (yy in y0 until y1) {
                    val row = yy * w
                    for (xx in x0 until x1) lookup[row + xx] = token
                }
                centers.add(Triple(token, (x0 + x1) / 2f, (y0 + y1) / 2f))
            }
            // Всё, что вне буквенных клавиш, относим к ближайшей букве.
            for (yy in 0 until h) {
                val row = yy * w
                val dy = yy + 0.5f
                for (xx in 0 until w) {
                    if (lookup[row + xx] >= 0) continue
                    val dx = xx + 0.5f
                    var best = Int.MAX_VALUE
                    var bestD = Float.MAX_VALUE
                    for ((token, cx, cy) in centers) {
                        val ddx = dx - cx
                        val ddy = dy - cy
                        val d = ddx * ddx + ddy * ddy
                        if (d < bestD) { bestD = d; best = token }
                    }
                    lookup[row + xx] = best
                }
            }
            return NearestKeyMap(w, h, lookup)
        }
    }
}

// ============================================================================
// Компактный CSR-трий словаря (tools/swipe/build_trie.py)
// ============================================================================

private class CompactTrie private constructor(
    private val buf: ByteBuffer,
    private val nodeCount: Int,
    private val edgeCount: Int,
    private val offsetsBase: Int,
    private val tokensBase: Int,
    private val childrenBase: Int,
    private val terminalBase: Int
) {
    fun start(node: Int): Int = buf.getInt(offsetsBase + node * 4)
    fun end(node: Int): Int = buf.getInt(offsetsBase + (node + 1) * 4)
    fun edgeToken(edge: Int): Int = buf.get(tokensBase + edge).toInt() and 0xFF
    fun edgeChild(edge: Int): Int = buf.getInt(childrenBase + edge * 4)
    fun isTerminal(node: Int): Boolean = buf.get(terminalBase + node).toInt() != 0

    companion object {
        fun load(context: Context, path: String): CompactTrie {
            val bytes = context.assets.open(path).use { it.readBytes() }
            val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            val magic = ByteArray(4)
            buf.get(magic)
            require(String(magic, Charsets.US_ASCII) == "NSTR") { "bad trie magic" }
            val version = buf.getInt(4)
            require(version == 1) { "bad trie version $version" }
            val nodes = buf.getInt(8)
            val edges = buf.getInt(12)
            val offsetsBase = 16
            val tokensBase = offsetsBase + (nodes + 1) * 4
            val childrenBase = tokensBase + edges
            val terminalBase = childrenBase + edges * 4
            require(terminalBase + nodes <= bytes.size) { "truncated trie asset" }
            return CompactTrie(buf, nodes, edges, offsetsBase, tokensBase, childrenBase, terminalBase)
        }
    }
}

private class TrieLogitsProcessor(
    private val trie: CompactTrie,
    private val wordTokenizer: WordTokenizer
) {
    fun process(logits: FloatArray, inputIds: List<Int>): FloatArray {
        var node = 0
        var i = 0
        // BeamSearch всегда начинает с <sos>; в трии его нет.
        if (inputIds.isNotEmpty() && inputIds[0] == wordTokenizer.sosTokenId) i = 1
        while (i < inputIds.size) {
            val token = inputIds[i]
            var next = -1
            for (e in trie.start(node) until trie.end(node)) {
                if (trie.edgeToken(e) == token) { next = trie.edgeChild(e); break }
            }
            if (next < 0) return logits
            node = next
            i++
        }
        val out = FloatArray(logits.size) { Float.NEGATIVE_INFINITY }
        for (e in trie.start(node) until trie.end(node)) {
            val tok = trie.edgeToken(e)
            if (tok in logits.indices) out[tok] = logits[tok]
        }
        if (trie.isTerminal(node)) {
            val eos = wordTokenizer.eosTokenId
            if (eos in logits.indices) out[eos] = logits[eos]
        }
        return out
    }
}

// ============================================================================
// Инференс: признаки → encode → beam search
// ============================================================================

private class Engine(
    private val module: Module,
    private val wordTokenizer: WordTokenizer,
    val layout: ModelLayout,
    private val nearest: NearestKeyMap,
    private val trie: CompactTrie
) {
    private val logitsProcessor = TrieLogitsProcessor(trie, wordTokenizer)
    private val sosToken = wordTokenizer.sosTokenId
    private val eosToken = wordTokenizer.eosTokenId
    private val width = layout.width.toFloat()
    private val height = layout.height.toFloat()

    fun decode(x: IntArray, y: IntArray, t: IntArray): List<Pair<String, Float>> {
        val n = x.size
        if (n < 3) return emptyList()
        val encoded = module.execute("encode", *extractFeatures(x, y, t))[0]
        val hyps = beamSearch(encoded)
        val out = ArrayList<Pair<String, Float>>(hyps.size)
        val seen = HashSet<String>()
        for (h in hyps) {
            val w = wordTokenizer.detokenize(h.tokens)
            if (w.isNotEmpty() && seen.add(w)) out.add(w to h.score)
        }
        return out
    }

    /** Повторяет TrajFeatsGetter + NearestKeysGetter из библиотеки-источника. */
    private fun extractFeatures(x: IntArray, y: IntArray, t: IntArray): Array<EValue> {
        val n = x.size
        val fx = FloatArray(n) { x[it].toFloat() }
        val fy = FloatArray(n) { y[it].toFloat() }
        val ft = FloatArray(n) { t[it].toFloat() }
        val dx = centralDiff(fx, ft)
        val dy = centralDiff(fy, ft)
        val ddx = centralDiff(dx, ft)
        val ddy = centralDiff(dy, ft)
        // layout [seq, 1, 6]: x/w, y/h, vx, vy, ax, ay
        val data = FloatArray(n * 6)
        for (i in 0 until n) {
            val o = i * 6
            data[o] = fx[i] / width
            data[o + 1] = fy[i] / height
            data[o + 2] = dx[i]
            data[o + 3] = dy[i]
            data[o + 4] = ddx[i]
            data[o + 5] = ddy[i]
        }
        val traj = Tensor.fromBlob(data, longArrayOf(n.toLong(), 1L, 6L))
        val near = IntArray(n) { nearest.nearest(x[it].coerceIn(0, layout.width - 1), y[it].coerceIn(0, layout.height - 1)) }
        val nearT = Tensor.fromBlob(near, longArrayOf(n.toLong(), 1L))
        return arrayOf(EValue.from(traj), EValue.from(nearT))
    }

    private fun centralDiff(a: FloatArray, t: FloatArray): FloatArray {
        val out = FloatArray(a.size)
        for (i in 1 until a.size - 1) {
            val dt = t[i + 1] - t[i - 1]
            out[i] = if (dt == 0f) 0f else (a[i + 1] - a[i - 1]) / dt
        }
        return out
    }

    private class Hypothesis(val score: Float, val tokens: List<Int>)

    private class Scored(val tokens: IntArray, val score: Float)

    private fun beamSearch(encoded: EValue): List<Scored> {
        val queue = PriorityQueue<Hypothesis>(compareBy { it.score })
        queue.add(Hypothesis(0f, listOf(sosToken)))
        val finals = ArrayList<Hypothesis>()
        val normFactor = 0.5f
        while (queue.isNotEmpty()) {
            val cur = queue.poll()!!
            val curTokens = cur.tokens
            val decoderInput = Tensor.fromBlob(
                curTokens.toIntArray(),
                longArrayOf(curTokens.size.toLong(), 1L)
            )
            val allLogits = module
                .execute("decode", EValue.from(decoderInput), encoded)
                .single()
                .toTensor()
            val seqLen = allLogits.shape()[0].toInt()
            val outDim = allLogits.shape()[2].toInt()
            val arr = allLogits.dataAsFloatArray
            val start = outDim * (seqLen - 1)
            val raw = FloatArray(outDim) { arr[start + it] }
            val processed = logitsProcessor.process(raw, curTokens)
            val logProbs = logSoftmax(processed)
            val top = logProbs.withIndex()
                .filter { it.value != Float.NEGATIVE_INFINITY }
                .sortedByDescending { it.value }
                .take(NstSwipeEngine.BEAM_WIDTH)
            for ((tokenId, tokenLogProb) in top) {
                val curLen = curTokens.size.toFloat()
                val denorm = cur.score * curLen.pow(normFactor)
                val newDenorm = denorm - tokenLogProb
                val newLen = curLen + 1
                val newScore = newDenorm / newLen.pow(normFactor)
                val newTokens = curTokens + tokenId
                val hyp = Hypothesis(newScore, newTokens)
                if (tokenId == eosToken || newTokens.size - 1 >= NstSwipeEngine.MAX_STEPS) {
                    finals.add(hyp)
                } else {
                    queue.add(hyp)
                }
            }
            if (queue.size > NstSwipeEngine.BEAM_WIDTH) {
                val best = ArrayList<Hypothesis>(NstSwipeEngine.BEAM_WIDTH)
                repeat(NstSwipeEngine.BEAM_WIDTH) { if (queue.isNotEmpty()) best.add(queue.poll()!!) }
                queue.clear()
                queue.addAll(best)
            }
        }
        return finals.sortedBy { it.score }.map { Scored(it.tokens.toIntArray(), it.score) }
    }

    private fun logSoftmax(input: FloatArray): FloatArray {
        var max = Float.NEGATIVE_INFINITY
        for (v in input) if (v > max) max = v
        if (max == Float.NEGATIVE_INFINITY) return input
        val exps = FloatArray(input.size) {
            val v = input[it]
            if (v == Float.NEGATIVE_INFINITY) 0f else kotlin.math.exp((v - max).toDouble()).toFloat()
        }
        var sum = 0f
        for (e in exps) sum += e
        val logSum = ln(sum.toDouble()).toFloat()
        return FloatArray(input.size) {
            if (input[it] == Float.NEGATIVE_INFINITY) Float.NEGATIVE_INFINITY else input[it] - max - logSum
        }
    }
}
