package com.stvupt.qscanner

import kotlin.math.ceil
import kotlin.math.sqrt

internal data class Stats(
    val mean: Double,
    val median: Double,
    val p95: Double,
    val min: Double,
    val max: Double,
    val stdDev: Double
)

internal fun computeStats(times: DoubleArray): Stats {
    val sorted = times.sortedArray()
    val n = sorted.size
    val mean = sorted.sum() / n
    val median = if (n % 2 == 0) (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0 else sorted[n / 2]
    val p95Index = maxOf(0, ceil(0.95 * n).toInt() - 1)
    val stdDev = if (n > 1) sqrt(sorted.sumOf { (it - mean) * (it - mean) } / (n - 1)) else 0.0
    return Stats(mean, median, sorted[p95Index], sorted.first(), sorted.last(), stdDev)
}

internal fun stdDev(values: DoubleArray): Double {
    val n = values.size
    if (n <= 1) return 0.0
    val mean = values.average()
    return sqrt(values.sumOf { (it - mean) * (it - mean) } / (n - 1))
}
