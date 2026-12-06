Parameter-space explorer
========================

Peak absolute magnitude in the LSST *g* band against the rest-frame time above
half maximum, :math:`t_{1/2}`, for prior draws of every model, with the known
transient classes. Select a region (box or lasso) to see which parameters
produce the flares inside it, and restrict the prior space with the range
sliders.

- **Histograms** (right) of the model chosen in the menu: flares in the region
  (colour), all its flares within the ranges (grey) and the prior (dashed). A
  newly drawn region switches the menu to the visible model with the most
  flares inside it.
- **Prior ranges** (below the plot) apply to every model with that parameter;
  the model's own parameters have their own ranges on the right.
- Hover over a point for its parameters, over a box for its references; click
  a legend entry to hide a model, or a table row to show its histograms; save
  the selected flares as CSV. The page follows the light or dark theme of the
  docs; the button at the top right switches it.

Each model has 1000 draws from its priors (:doc:`models`), with the Eddington
ratio and radiative efficiency at their defaults; only draws with a flare
brighter than :math:`M = -5` are shown. The four Ma+24 components and the
Tagawa+24 shock-cooling window are shown separately. Regenerate the data after
changing a model or a prior:

.. code-block:: bash

   python examples/explorer.py            # writes docs/_static/explorer/explorer_data.js

.. raw:: html

   <iframe src="_static/explorer/explorer.html" title="DarkFlare parameter-space explorer"
           style="width:100%; height:1350px; border:1px solid var(--color-background-border); border-radius:4px;"></iframe>
   <p><a href="_static/explorer/explorer.html" target="_blank">Open the explorer in a full window</a></p>
