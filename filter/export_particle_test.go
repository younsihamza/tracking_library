package filter

// SystematicIndices exposes systematic resampling with a fixed random offset,
// for comparison with Stone Soup's resampler with its offset pinned.
func SystematicIndices(weights []float64, u float64) []int { return systematicIndices(weights, u) }
