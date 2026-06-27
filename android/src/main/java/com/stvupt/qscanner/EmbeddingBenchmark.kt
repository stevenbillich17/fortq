package com.stvupt.qscanner

import android.content.Context
import android.os.Build
import android.os.Debug
import android.util.Log
import java.io.File
import java.util.Locale

class EmbeddingBenchmark(
    private val context: Context,
    private val modelName: String = "distilbert",
    private val modelAssetPath: String = "distilbert/model.onnx",
    private val vocabAssetPath: String = "distilbert/vocab.txt",
    private val tokenizer: OnDeviceTokenizer = Tokenizer(context, vocabAssetPath)
) {
    data class BenchmarkRow(
        val runId: Int,
        val messageId: Int,
        val charCount: Int,
        val tokenCount: Int,
        val embedTimeMs: Double
    )

    data class RunStats(
        val runId: Int,
        val mean: Double,
        val median: Double,
        val p95: Double,
        val min: Double,
        val max: Double,
        val stdDev: Double,
        val heapPeakMb: Double,
        val nativeHeapPeakMb: Double
    )

    data class BenchmarkSummary(
        val modelName: String,
        val modelAssetPath: String,
        val vocabAssetPath: String,
        val benchmarkMode: BenchmarkMode,
        val runsCount: Int,
        val messageCount: Int,
        val avgChars: Double,
        val avgTokens: Double,
        val runStats: List<RunStats>,
        val crossRunMeanMs: Double,
        val crossRunStdMs: Double,
        val crossRunCvPct: Double,
        val modelLoaded: Boolean,
        val csvPath: String,
        val summaryPath: String
    )

    data class FoldStats(
        val foldId: Int,
        val messageCount: Int,
        val avgCharCount: Double,
        val mean: Double,
        val median: Double,
        val p95: Double,
        val min: Double,
        val max: Double
    )

    data class KFoldSummary(
        val modelName: String,
        val modelAssetPath: String,
        val k: Int,
        val benchmarkMode: BenchmarkMode,
        val foldStats: List<FoldStats>,
        val csvPath: String,
        val summaryPath: String
    )

    fun run(
        assetName: String = "sample_data.txt",
        mode: BenchmarkMode = BenchmarkMode.WARM,
        runs: Int = 5
    ): BenchmarkSummary {
        val messages = loadMessages(assetName)
        if (messages.isEmpty()) return emptyBenchmarkSummary(mode, runs)

        val rows = ArrayList<BenchmarkRow>(messages.size * runs)
        val runStatsList = ArrayList<RunStats>(runs)
        var modelLoaded = false

        for (runId in 1..runs) {
            Embedder(context, modelAssetPath).use { embedder ->
                modelLoaded = embedder.isModelLoaded()

                if (mode == BenchmarkMode.WARM) {
                    val warmupCount = minOf(5, messages.size)
                    for (i in 0 until warmupCount) {
                        val ids = tokenizer.tokenize(messages[i])
                        embedder.embed(ids, LongArray(ids.size) { 1L })
                    }
                }

                var peakHeapMb = currentHeapMb()
                var peakNativeHeapMb = currentNativeHeapMb()
                val times = DoubleArray(messages.size)

                messages.forEachIndexed { idx, text ->
                    val ids = tokenizer.tokenize(text)
                    val mask = LongArray(ids.size) { 1L }
                    val start = System.nanoTime()
                    embedder.embed(ids, mask)
                    val end = System.nanoTime()
                    peakHeapMb = maxOf(peakHeapMb, currentHeapMb())
                    peakNativeHeapMb = maxOf(peakNativeHeapMb, currentNativeHeapMb())
                    val timeMs = (end - start) / 1_000_000.0
                    times[idx] = timeMs
                    rows.add(BenchmarkRow(runId, idx + 1, text.length, ids.size, timeMs))
                }

                val s = computeStats(times)
                runStatsList.add(RunStats(runId, s.mean, s.median, s.p95, s.min, s.max, s.stdDev, peakHeapMb, peakNativeHeapMb))
            }
        }

        val runMeans = DoubleArray(runs) { i -> runStatsList[i].mean }
        val crossMean = runMeans.average()
        val crossStd = stdDev(runMeans)
        val crossCv = if (crossMean > 0.0) (crossStd / crossMean) * 100.0 else 0.0

        val firstRunRows = rows.filter { it.runId == 1 }
        val avgChars = firstRunRows.map { it.charCount }.average()
        val avgTokens = firstRunRows.map { it.tokenCount }.average()

        val outDir = File(context.filesDir, "benchmarks_mem").apply { mkdirs() }
        val csvFile = File(outDir, "embedding_benchmark_${modelName}.csv")
        val summaryFile = File(outDir, "embedding_benchmark_${modelName}.json")

        csvFile.bufferedWriter().use { w ->
            w.appendLine("run_id,message_id,char_count,token_count,embedding_time_ms")
            rows.forEach { r ->
                w.appendLine(
                    "${r.runId},${r.messageId},${r.charCount},${r.tokenCount},${"%.3f".format(Locale.US, r.embedTimeMs)}"
                )
            }
        }

        writeSummaryJson(summaryFile, assetName, mode, runs, messages.size, avgChars, avgTokens, runStatsList, crossMean, crossStd, crossCv, modelLoaded)
        Log.i(TAG, "Embedding benchmark complete for $modelName. CSV: ${csvFile.absolutePath}")

        return BenchmarkSummary(
            modelName, modelAssetPath, vocabAssetPath, mode, runs, messages.size,
            avgChars, avgTokens, runStatsList, crossMean, crossStd, crossCv,
            modelLoaded, csvFile.absolutePath, summaryFile.absolutePath
        )
    }

    // Stratified K-Fold by message length: sorts by char_count and assigns fold IDs cyclically,
    // so each fold has a similar length distribution rather than one fold getting all short messages.
    fun runKFold(
        assetName: String = "sample_data.txt",
        k: Int = 5,
        mode: BenchmarkMode = BenchmarkMode.WARM
    ): KFoldSummary {
        val messages = loadMessages(assetName)
        if (messages.isEmpty()) return KFoldSummary(modelName, modelAssetPath, k, mode, emptyList(), "", "")

        val foldAssignment = stratifiedFoldAssignment(messages, k)

        val outDir = File(context.filesDir, "benchmarks_mem").apply { mkdirs() }
        val csvFile = File(outDir, "embedding_kfold_${modelName}.csv")
        val summaryFile = File(outDir, "embedding_kfold_${modelName}.json")

        val foldStatsList = ArrayList<FoldStats>(k)
        val csvRows = ArrayList<String>(messages.size + 1)
        csvRows.add("fold_id,message_id,char_count,token_count,embedding_time_ms")

        Embedder(context, modelAssetPath).use { embedder ->
            if (mode == BenchmarkMode.WARM) {
                val warmupCount = minOf(5, messages.size)
                for (i in 0 until warmupCount) {
                    val ids = tokenizer.tokenize(messages[i])
                    embedder.embed(ids, LongArray(ids.size) { 1L })
                }
            }

            for (foldId in 0 until k) {
                val foldIndices = messages.indices.filter { foldAssignment[it] == foldId }
                val times = DoubleArray(foldIndices.size)
                foldIndices.forEachIndexed { localIdx, origIdx ->
                    val text = messages[origIdx]
                    val ids = tokenizer.tokenize(text)
                    val mask = LongArray(ids.size) { 1L }
                    val start = System.nanoTime()
                    embedder.embed(ids, mask)
                    val end = System.nanoTime()
                    val timeMs = (end - start) / 1_000_000.0
                    times[localIdx] = timeMs
                    csvRows.add(
                        "$foldId,${origIdx + 1},${text.length},${ids.size},${"%.3f".format(Locale.US, timeMs)}"
                    )
                }
                val s = computeStats(times)
                val avgCharCount = foldIndices.map { messages[it].length }.average()
                foldStatsList.add(FoldStats(foldId, foldIndices.size, avgCharCount, s.mean, s.median, s.p95, s.min, s.max))
            }
        }

        csvFile.bufferedWriter().use { w -> csvRows.forEach { w.appendLine(it) } }
        writeKFoldJson(summaryFile, assetName, k, mode, foldStatsList)

        Log.i(TAG, "K-Fold embedding benchmark complete for $modelName.")
        return KFoldSummary(modelName, modelAssetPath, k, mode, foldStatsList, csvFile.absolutePath, summaryFile.absolutePath)
    }

    private fun stratifiedFoldAssignment(messages: List<String>, k: Int): IntArray {
        val assignment = IntArray(messages.size)
        val sortedByLen = messages.indices.sortedBy { messages[it].length }
        sortedByLen.forEachIndexed { sortedIdx, origIdx ->
            assignment[origIdx] = sortedIdx % k
        }
        return assignment
    }

    private fun loadMessages(assetName: String): List<String> =
        context.assets.open(assetName).bufferedReader().useLines { lines ->
            lines.map { it.trimEnd() }.filter { it.isNotBlank() }.toList()
        }

    private fun currentHeapMb(): Double {
        val rt = Runtime.getRuntime()
        return (rt.totalMemory() - rt.freeMemory()).toDouble() / (1024.0 * 1024.0)
    }

    private fun currentNativeHeapMb(): Double =
        Debug.getNativeHeapAllocatedSize().toDouble() / (1024.0 * 1024.0)

    private fun emptyBenchmarkSummary(mode: BenchmarkMode, runs: Int) = BenchmarkSummary(
        modelName, modelAssetPath, vocabAssetPath, mode, runs,
        0, 0.0, 0.0, emptyList(), 0.0, 0.0, 0.0, false, "", ""
    )

    private fun writeSummaryJson(
        file: File, assetName: String, mode: BenchmarkMode, runs: Int,
        messageCount: Int, avgChars: Double, avgTokens: Double,
        runStats: List<RunStats>, crossMean: Double, crossStd: Double, crossCv: Double,
        modelLoaded: Boolean
    ) {
        file.bufferedWriter().use { w ->
            w.appendLine("{")
            w.appendLine("  \"device\": {")
            w.appendLine("    \"manufacturer\": \"${Build.MANUFACTURER}\",")
            w.appendLine("    \"model\": \"${Build.MODEL}\",")
            w.appendLine("    \"sdk\": ${Build.VERSION.SDK_INT},")
            w.appendLine("    \"release\": \"${Build.VERSION.RELEASE}\"")
            w.appendLine("  },")
            w.appendLine("  \"model\": {")
            w.appendLine("    \"name\": \"$modelName\",")
            w.appendLine("    \"model_asset\": \"$modelAssetPath\",")
            w.appendLine("    \"vocab_asset\": \"$vocabAssetPath\",")
            w.appendLine("    \"model_loaded\": $modelLoaded")
            w.appendLine("  },")
            w.appendLine("  \"dataset\": {")
            w.appendLine("    \"asset\": \"$assetName\",")
            w.appendLine("    \"message_count\": $messageCount,")
            w.appendLine("    \"avg_chars\": ${"%.3f".format(Locale.US, avgChars)},")
            w.appendLine("    \"avg_tokens\": ${"%.3f".format(Locale.US, avgTokens)}")
            w.appendLine("  },")
            w.appendLine("  \"benchmark_config\": {")
            w.appendLine("    \"mode\": \"$mode\",")
            w.appendLine("    \"runs\": $runs")
            w.appendLine("  },")
            w.appendLine("  \"per_run_stats\": [")
            runStats.forEachIndexed { i, r ->
                val comma = if (i < runStats.size - 1) "," else ""
                w.appendLine("    {")
                w.appendLine("      \"run_id\": ${r.runId},")
                w.appendLine("      \"mean_ms\": ${"%.3f".format(Locale.US, r.mean)},")
                w.appendLine("      \"median_ms\": ${"%.3f".format(Locale.US, r.median)},")
                w.appendLine("      \"p95_ms\": ${"%.3f".format(Locale.US, r.p95)},")
                w.appendLine("      \"min_ms\": ${"%.3f".format(Locale.US, r.min)},")
                w.appendLine("      \"max_ms\": ${"%.3f".format(Locale.US, r.max)},")
                w.appendLine("      \"std_dev_ms\": ${"%.3f".format(Locale.US, r.stdDev)},")
                w.appendLine("      \"heap_peak_mb\": ${"%.3f".format(Locale.US, r.heapPeakMb)},")
                w.appendLine("      \"native_heap_peak_mb\": ${"%.3f".format(Locale.US, r.nativeHeapPeakMb)}")
                w.appendLine("    }$comma")
            }
            w.appendLine("  ],")
            w.appendLine("  \"cross_run\": {")
            w.appendLine("    \"mean_ms\": ${"%.3f".format(Locale.US, crossMean)},")
            w.appendLine("    \"std_ms\": ${"%.3f".format(Locale.US, crossStd)},")
            w.appendLine("    \"cv_pct\": ${"%.2f".format(Locale.US, crossCv)}")
            w.appendLine("  }")
            w.appendLine("}")
        }
    }

    private fun writeKFoldJson(file: File, assetName: String, k: Int, mode: BenchmarkMode, folds: List<FoldStats>) {
        file.bufferedWriter().use { w ->
            w.appendLine("{")
            w.appendLine("  \"model\": {")
            w.appendLine("    \"name\": \"$modelName\",")
            w.appendLine("    \"model_asset\": \"$modelAssetPath\"")
            w.appendLine("  },")
            w.appendLine("  \"dataset\": { \"asset\": \"$assetName\" },")
            w.appendLine("  \"benchmark_config\": { \"mode\": \"$mode\", \"k\": $k },")
            w.appendLine("  \"folds\": [")
            folds.forEachIndexed { i, f ->
                val comma = if (i < folds.size - 1) "," else ""
                w.appendLine("    {")
                w.appendLine("      \"fold_id\": ${f.foldId},")
                w.appendLine("      \"message_count\": ${f.messageCount},")
                w.appendLine("      \"avg_char_count\": ${"%.1f".format(Locale.US, f.avgCharCount)},")
                w.appendLine("      \"mean_ms\": ${"%.3f".format(Locale.US, f.mean)},")
                w.appendLine("      \"median_ms\": ${"%.3f".format(Locale.US, f.median)},")
                w.appendLine("      \"p95_ms\": ${"%.3f".format(Locale.US, f.p95)},")
                w.appendLine("      \"min_ms\": ${"%.3f".format(Locale.US, f.min)},")
                w.appendLine("      \"max_ms\": ${"%.3f".format(Locale.US, f.max)}")
                w.appendLine("    }$comma")
            }
            w.appendLine("  ]")
            w.appendLine("}")
        }
    }

    companion object {
        private const val TAG = "EmbeddingBenchmark"
    }
}
