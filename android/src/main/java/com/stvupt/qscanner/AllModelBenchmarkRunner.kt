package com.stvupt.qscanner

import android.content.Context
import java.io.File

class AllModelBenchmarkRunner(private val context: Context) {
    data class AllResults(
        val tokenizerSummaries: List<TokenizerBenchmark.BenchmarkSummary>,
        val embeddingSummaries: List<EmbeddingBenchmark.BenchmarkSummary>,
        val tokenizerKFoldSummaries: List<TokenizerBenchmark.KFoldSummary>,
        val embeddingKFoldSummaries: List<EmbeddingBenchmark.KFoldSummary>,
        val tokenizerOutputDir: String,
        val embeddingOutputDir: String
    )

    fun run(
        assetName: String = "sample_data.txt",
        mode: BenchmarkMode = BenchmarkMode.WARM,
        runs: Int = 5,
        kFolds: Int = 5
    ): AllResults {
        DeviceProfile.dump(context)

        val tokenizerSummaries = ArrayList<TokenizerBenchmark.BenchmarkSummary>(ModelRegistry.models.size)
        val embeddingSummaries = ArrayList<EmbeddingBenchmark.BenchmarkSummary>(ModelRegistry.models.size)
        val tokenizerKFoldSummaries = ArrayList<TokenizerBenchmark.KFoldSummary>(ModelRegistry.models.size)
        val embeddingKFoldSummaries = ArrayList<EmbeddingBenchmark.KFoldSummary>(ModelRegistry.models.size)

        for (model in ModelRegistry.models) {
            // Build the correct tokenizer once and share it so loading time is not counted in timings.
            val tokenizer: OnDeviceTokenizer = when (model.tokenizerType) {
                TokenizerType.WORD_PIECE -> Tokenizer(context, model.vocabAssetPath)
                TokenizerType.BYTE_LEVEL_BPE -> ByteLevelBpeTokenizer(context, model.tokenizerJsonAssetPath)
            }

            val tokenizerBenchmark = TokenizerBenchmark(
                context = context,
                modelName = model.name,
                vocabAssetPath = model.vocabAssetPath,
                tokenizer = tokenizer
            )
            tokenizerSummaries.add(tokenizerBenchmark.run(assetName, mode, runs))
            tokenizerKFoldSummaries.add(tokenizerBenchmark.runKFold(assetName, kFolds, mode))

            val embeddingBenchmark = EmbeddingBenchmark(
                context = context,
                modelName = model.name,
                modelAssetPath = model.modelAssetPath,
                vocabAssetPath = model.vocabAssetPath,
                tokenizer = tokenizer
            )
            embeddingSummaries.add(embeddingBenchmark.run(assetName, mode, runs))
            embeddingKFoldSummaries.add(embeddingBenchmark.runKFold(assetName, kFolds, mode))
        }

        val tokenizerOutputDir = File(context.filesDir, "benchmarks").absolutePath
        val embeddingOutputDir = File(context.filesDir, "benchmarks_mem").absolutePath
        return AllResults(tokenizerSummaries, embeddingSummaries, tokenizerKFoldSummaries, embeddingKFoldSummaries, tokenizerOutputDir, embeddingOutputDir)
    }
}
