Channel bed slope
-----------------

:obj:`~sandplover.plan.compute_channel_slope` estimates the bed slope along one
channel path, from the inlet to the shoreline. It builds a graph from the channel
centerline, finds the path from the inlet that is cheapest to travel (short and
deep), and fits a line to bed elevation against distance along that path.

.. plot::
    :include-source:
    :context: close-figs

    golf = spl.sample_data.golf()
    eta = golf["eta"][-1, :, :]

    channelmask = spl.mask.ChannelMask(
        eta, golf["velocity"][-1, :, :],
        elevation_threshold=0, flow_threshold=0.3
    )
    landmask = spl.mask.LandMask(eta, elevation_threshold=0)
    shorelinemask = spl.mask.ShorelineMask(eta, elevation_threshold=0)

    slope, details = spl.plan.compute_channel_slope(
        channelmask,
        eta,
        golf["depth"][-1, :, :],
        shorelinemask,
        origin=(int(golf.aux["L0"]), int(golf.aux["CTR"])),  # (row, col) indices
        landmask=landmask,
        return_details=True,
    )

Check the path that was used before interpreting the slope. The path ends at
whichever eligible shoreline pixel is cheapest to reach, so it may follow a side
channel rather than the one you have in mind. A noisy bed profile also means
the fitted slope is sensitive to the choice of path and time step.

.. plot::
    :include-source:
    :context: close-figs

    path = details["path_coords"]  # (row, col) indices

    fig, ax = plt.subplots(2, 1, figsize=(8, 7))
    ax[0].imshow(eta, vmin=-5, vmax=1)
    ax[0].plot(path[:, 1], path[:, 0], color="red")
    ax[1].plot(details["s"], details["eta_path"], marker=".", color="k")
    ax[1].plot(
        details["s"],
        details["mean_slope"] * details["s"] + details["b_fit"],
        color="red",
    )
    ax[1].set_xlabel("distance along path [m]")
    ax[1].set_ylabel("bed elevation [m]")
    ax[1].set_title(f"slope: {slope:.2e}")
    plt.tight_layout()
    plt.show()
