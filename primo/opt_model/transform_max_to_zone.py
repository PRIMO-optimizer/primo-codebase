import logging
import pandas as pd
from primo.data_parser.default_data import WELL_BASED_METRICS, WELL_PAIR_METRICS

LOGGER = logging.getLogger(__name__)


def modify_data_based_on_zones(model_inputs):
    wd = model_inputs.config.well_data
    eff_metrics = wd.config.efficiency_metrics

    for metric in eff_metrics.selected_metrics:
        binned_values = [
            (1 - eta) * getattr(model_inputs.config, f"max_{metric.name}")
            for eta in metric.zone_data.efficiency.values()
        ]
        LOGGER.warning(f"Updating the well data for efficiency metric {metric.name}")

        if metric.name in WELL_BASED_METRICS:
            zone_values = pd.cut(
                wd[metric.data_col_name],
                bins=metric.zone_data.points,
                labels=metric.zone_data.zones,
                include_lowest=True,
                precision=4,
            )
            wd.data[metric.data_col_name] = zone_values.astype(int).replace(
                dict(zip(metric.zone_data.zones, binned_values))
            )

        elif metric.name in WELL_PAIR_METRICS:
            for pair_data in model_inputs.pairwise_metrics.values():
                zone_values = pd.cut(
                    pair_data[metric.name],
                    bins=metric.zone_data.points,
                    labels=metric.zone_data.zones,
                    include_lowest=True,
                    precision=4,
                )
                pair_data[metric.name] = zone_values.astype(int).replace(
                    dict(zip(metric.zone_data.zones, binned_values))
                )
