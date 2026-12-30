def histogram_similarity(signal1, signal2, bins=50, plot=False):
    """
    Compute the histogram similarity between two signals.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    if np.all(signal1 == signal1[0]) or np.all(signal2 == signal2[0]):
        print("Warning: One of the signals is constant.")
        return np.nan, np.nan

    hist1, bin_edges = np.histogram(signal1, bins=bins, density=True)
    hist2, _ = np.histogram(signal2, bins=bin_edges, density=True)
    if np.sum(hist1) == 0 or np.sum(hist2) == 0:
        print("Warning: One of the histograms is all zeros.")
        return np.nan, np.nan
    hist1 = hist1 / np.sum(hist1)
    hist2 = hist2 / np.sum(hist2)

    # Histogram intersection
    intersection = np.sum(np.minimum(hist1, hist2))
    print(f"Intersection: {intersection}")
    # Histogram correlation
    correlation = np.corrcoef(hist1, hist2)[0, 1]

    if plot:
        plt.figure(figsize=(8,4))
        plt.plot(bin_edges[:-1], hist1, label='Signal 1')
        plt.plot(bin_edges[:-1], hist2, label='Signal 2')
        plt.legend()
        plt.title('Histogram Comparison')
        plt.show()

    return intersection, correlation