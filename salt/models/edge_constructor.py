import torch
from torch import nn

from salt.stypes import Tensors, Vars
from salt.utils.edge_features import calculate_edge_features, check_edge_config


class EdgeConstructor(nn.Module):
    """Constructs edge features for a specified input modality.

    Parameters
    ----------
    input_name : str
        Name of the input modality to construct edge features for.
    edge_features : list[str]
        List of edge feature names to compute (e.g., ``["dR", "mass"]``).
    variables : Vars
        A dictionary mapping input names to their feature lists.
    indices_map : dict | None, optional
        Mapping from feature name to index within the input features tensor.
    edge_norm : dict[str, dict[str, float]] | None, optional
        Per-feature ``mean`` and ``std`` used to standardise the edge features.

    Raises
    ------
    ValueError
        If ``edge_norm`` has no entry for one of the edge features, or a non-finite
        or zero ``mean``/``std``.
    """

    def __init__(
        self,
        input_name: str,
        edge_features: list[str],
        variables: Vars,
        indices_map: dict | None = None,
        edge_norm: dict[str, dict[str, float]] | None = None,
    ) -> None:
        super().__init__()
        self.edge_norm = edge_norm is not None
        if edge_norm is not None:
            if missing := set(edge_features) - set(edge_norm):
                raise ValueError(f"Missing edge_norm entries for {missing}.")
            means = [edge_norm[f]["mean"] for f in edge_features]
            stds = [edge_norm[f]["std"] for f in edge_features]
            if not torch.isfinite(torch.tensor(means + stds)).all() or 0 in stds:
                raise ValueError(f"Non-finite or zero edge_norm values in {edge_norm}.")
            self.register_buffer("e_means", torch.tensor(means))
            self.register_buffer("e_stds", torch.tensor(stds))
        self.input_name = input_name
        self.edge_features = edge_features
        if indices_map is None:
            check_edge_config(edge_features, variables[input_name])
            self.indices_map = {}
            for i, var_name in enumerate(variables[input_name]):
                self.indices_map[var_name] = i
        else:
            check_edge_config(edge_features, list(indices_map.keys()))
            self.indices_map = indices_map

    def forward(self, inputs: Tensors) -> Tensors:
        """Compute the edge features and add them to the inputs dict.

        Parameters
        ----------
        inputs : Tensors
            Input tensors, updated with an ``_edge_features_<input_name>`` entry.

        Returns
        -------
        Tensors
            The updated inputs.
        """
        x = inputs[self.input_name]
        ebatch = calculate_edge_features(x, self.indices_map, self.edge_features)
        if self.edge_norm:
            ebatch = (ebatch - self.get_buffer("e_means")) / self.get_buffer("e_stds")
        inputs[f"_edge_features_{self.input_name}"] = ebatch
        return inputs
