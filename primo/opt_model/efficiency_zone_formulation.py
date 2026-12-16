#################################################################################
# PRIMO - The P&A Project Optimizer was produced by the National Energy
# Technology Laboratory (NETL).
#
# NOTICE. This Software was developed under funding from the U.S. Government
# and the U.S. Government consequently retains certain rights. As such, the
# U.S. Government has been granted for itself and others acting on its behalf
# a paid-up, nonexclusive, irrevocable, worldwide license in the Software to
# reproduce, distribute copies to the public, prepare derivative works, and
# perform publicly and display publicly, and to permit others to do so.
#################################################################################

# Standard libs
import logging
import time
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

# Installed libs
import networkx as nx
import pandas as pd
from pyomo.core.base.block import BlockData, declare_custom_block
from pyomo.environ import (
    Binary,
    Constraint,
    NonNegativeReals,
    Set,
    UnitInterval,
    Var,
)

# User-defined libs
from primo.data_parser.metric_data import Metric

LOGGER = logging.getLogger(__name__)


@dataclass
class ForbiddenWellPairGraph:
    """Graph whose edges denote forbidden well pairs"""

    zone_wells: pd.Series
    time_limit: float = 2.0

    def __post_init__(self):
        self.set_well_pairs = set(self.zone_wells)
        self.cliques = None
        self.compute_cliques()
        if not self.has_covered_all_edges(self.cliques):
            raise RuntimeError("Some edges are not covered!")

    @staticmethod
    def sort_cliques(cliques: list[list]):
        """
        Sorts the cliques in descending order of clique sizes, and ensures that the
        nodes in each clique are in ascending order.
        """
        sorted_cliques = sorted(cliques, key=len, reverse=True)
        return [sorted(n) for n in sorted_cliques]

    def get_missing_edges(self, cliques: list[list]):
        """Returns uncovered edges"""
        covered_edges = {e for sg in cliques for e in combinations(sorted(sg), 2)}
        return self.set_well_pairs - covered_edges

    def compute_cliques(self):
        """Identifies maximal cliques for a given graph"""
        graph = nx.Graph()
        graph.add_edges_from(self.zone_wells)
        cliques = []
        start_time = time.perf_counter()
        has_time_out = False

        for cq in nx.find_cliques(graph):
            cliques.append(cq)

            if time.perf_counter() - start_time > self.time_limit:
                LOGGER.warning(
                    "Entire set of cliques could not be generated within time limit"
                )
                has_time_out = True
                break

        cliques = self.sort_cliques(cliques)
        if not has_time_out and len(cliques) <= len(self.zone_wells):
            # All cliques were enumerated within time limit, and using cliques
            # reduces the total number of constraints.
            LOGGER.info(
                "Cardinality of cliques < cardinality of edges, so using all cliques."
            )
            self.cliques = cliques
            return

        LOGGER.warning(
            f"Time out: {has_time_out}. Number of cliques is more than the "
            f"number of edges. \n\tGenerating a subset of cliques using heuristics."
        )
        if not has_time_out:
            # All cliques were enumerated, but their number is higher than the
            # number of edges. Discard some cliques
            self.cliques = self.condense_clique_set(cliques)
            return

        # Code reaches here only if the complete set of cliques is not enumerated
        self.cliques = self.condense_clique_set(cliques)

    def get_heuristic_clique_subset(self, graph: nx.Graph):
        """Identifies a subset of cliques using a heuristic"""
        cliques = []
        start_time = time.perf_counter()
        sg = graph.copy()
        LOGGER.info("Constructing a subset of cliques")
        uncovered_edges = self.set_well_pairs.copy()

        while time.perf_counter() - start_time <= 5 * self.time_limit:
            current_max_clique = nx.approximation.max_clique(sg)
            if len(current_max_clique) <= 2:
                LOGGER.info("Unable to find cliques of size 3 or higher.")
                break

            # Identified a clique of size 3 or higher
            cliques.append(sorted(list(current_max_clique)))
            uncovered_edges -= set(combinations(cliques[-1], 2))

            # Create a sub-graph by deleting the nodes from identified clique
            sg = sg.subgraph(sg.nodes - current_max_clique)

        LOGGER.info(
            f"Number of well pairs: {len(self.zone_wells)}. "
            f"Number of cliques: {len(cliques) + len(uncovered_edges)}"
        )

        return cliques + list(uncovered_edges)

    def condense_clique_set(self, cliques: list):
        """Reduces the number of cliques"""
        reduced_cliques = []
        uncovered_edges = self.set_well_pairs.copy()

        for sg in cliques:
            edges = set(combinations(sg, 2))
            if len(uncovered_edges.intersection(edges)) >= 2:
                # Clique eliminates at least two edges, so retain it
                reduced_cliques.append(sg)
                uncovered_edges -= edges

            if len(uncovered_edges) == 0:
                # All edges are covered
                break

        LOGGER.info(
            f"Number of well pairs: {len(self.zone_wells)}. Condensed number "
            f"of cliques from {len(cliques)} to: {len(reduced_cliques)}, "
            f"{len(uncovered_edges)} = {len(reduced_cliques) + len(uncovered_edges)}"
        )
        return reduced_cliques + list(uncovered_edges)

    def has_covered_all_edges(self, cliques: list):
        """Checks whether all the edges are covered or not"""
        return len(self.get_missing_edges(cliques)) == 0


@declare_custom_block("ZoneFormulationBlock", rule="compute_metric_score")
class ZoneFormulationBlockData(BlockData):
    """Template for building zone-based efficiency model"""

    @property
    def cluster_model(self):
        """Returns a pointer to the cluster model"""
        return self.parent_block().parent_block()

    @property
    def plugging_campaign_model(self):
        """
        Returns a pointer to the plugging campaign model
        """
        return self.parent_block().parent_block().parent_block()

    # pylint: disable = unused-argument, attribute-defined-outside-init
    def compute_metric_score(
        self, *args, zone_wells: pd.Series, metric: Metric, model_type: str
    ):
        """Builds the zone-based efficiency model for a given metric

        Parameters
        ----------
        zone_wells : pd.Series
            Vector containing zone data. Index contains well index (for well
            based metrics) or well pairs (for well pair metrics), and values
            contain zone number.

        metric : Metric
            Object containing metric data

        model_type : str
            Describes the type of constraints (Valid values: "weak" or "strong")
        """
        if metric.metric_type == "num_wells":
            self._build_num_wells_model(metric=metric)
            return

        cm = self.cluster_model
        self.score = Var(
            domain=NonNegativeReals,
            doc="Efficiency score for this metric",
        )
        if len(zone_wells) == 0:
            # This happens for pairwise metrics in the case of single well clusters.
            # Set of well pairs is null for single well clusters.
            LOGGER.warning(
                f"Fixing {metric.name} score to zero in cluster {cm.index()}, "
                f"because it is likely a single well cluster."
            )
            self.score.fix(0)
            return

        unique_zones = zone_wells.unique().astype(int)
        unique_zones.sort()
        self.set_zones = Set(initialize=unique_zones.tolist())
        self.select_zone = Var(
            self.set_zones,
            domain=Binary,
            doc="Binary variable associated with each zone",
        )
        LOGGER.info(
            f"Metric {metric.name} in cluster {cm.index()} has {len(unique_zones)} "
            f"zones between {min(self.set_zones)} - {max(self.set_zones)}"
        )
        self.choose_single_zone = Constraint(
            expr=sum(self.select_zone[:]) == cm.select_cluster
        )

        # The following variable helps to set efficiency to zero for well pair
        # metrics if a single-well project is chosen. It also helps in adjusting
        # the efficiency scores so that larger projects become attractive.
        mult_factor = {
            n: self.parent_block().num_wells_adjustment[n] for n in cm.set_num_wells
        }
        if 1 in mult_factor and metric.metric_type == "well_pair":
            mult_factor[1] = 0

        if len(self.set_zones) == 1:
            # No constraint on which wells/well pairs can be selected.
            # So, no need to introduce auxiliary variables in this case
            _score = (
                metric.effective_weight
                * metric.zone_data.efficiency[min(self.set_zones)]
            )
            self.calculate_score = Constraint(
                expr=self.score
                == sum(
                    mult_factor[n] * _score * n * cm.num_wells_var[n]
                    for n in cm.set_num_wells
                )
            )
            return

        self.num_wells_var_zone = Var(
            cm.set_num_wells,
            self.set_zones,
            domain=UnitInterval,
            doc="Auxiliary variable = num_wells_var * select_zone",
        )

        # Based on the zone, some num_wells_var variables can be set to zero
        max_num_wells_in_project = max(cm.set_num_wells)
        if metric.metric_type == "well_based":
            for zone in self.set_zones:
                num_wells_in_zone = len(zone_wells[zone_wells <= zone])
                # Project cannot have more than this number if this zone is selected
                for n in range(num_wells_in_zone + 1, max_num_wells_in_project + 1):
                    self.num_wells_var_zone[n, zone].fix(0)
        else:
            # The following map helps identify the maximum number of wells we can
            # select based on the number of well pairs in a zone.
            num_pair_num_well_map = self.parent_block().num_well_pairs_num_wells_map
            for zone in self.set_zones:
                num_well_pairs_in_zone = len(zone_wells[zone_wells <= zone])
                num_wells_in_zone = num_pair_num_well_map[num_well_pairs_in_zone]
                for n in range(num_wells_in_zone + 1, max_num_wells_in_project + 1):
                    self.num_wells_var_zone[n, zone].fix(0)

        @self.Constraint(self.set_zones)
        def rlt_choose_one_num_wells_var(blk, z):
            return sum(blk.num_wells_var_zone[:, z]) == self.select_zone[z]

        @self.Constraint(cm.set_num_wells)
        def rlt_num_wells_var_definition(blk, n):
            return cm.num_wells_var[n] == sum(blk.num_wells_var_zone[n, :])

        coeff = metric.zone_data.efficiency
        self.calculate_score = Constraint(
            expr=self.score
            == metric.effective_weight
            * sum(
                mult_factor[n] * n * coeff[z] * self.num_wells_var_zone[n, z]
                for n in cm.set_num_wells
                for z in self.set_zones
            )
        )

        if metric.metric_type == "well_based" and model_type == "weak":
            # The remaining variables are not necessary, so skipping them
            self._build_weaker_well_based_model(zone_wells)
            return

        self.select_well_zone = Var(
            cm.set_wells,
            self.set_zones,
            domain=UnitInterval,
            doc="Auxiliary variable = select_well * select_zone",
        )

        # Convex hull of the bilinear terms
        @self.Constraint(self.set_zones)
        def rlt_compute_num_wells_constraint(blk, z):
            return sum(blk.select_well_zone[:, z]) == sum(
                n * blk.num_wells_var_zone[n, z] for n in cm.set_num_wells
            )

        @self.Constraint(cm.set_wells)
        def rlt_select_well_definition(blk, w):
            return cm.select_well[w] == sum(blk.select_well_zone[w, :])

        @self.Constraint(cm.set_wells, self.set_zones)
        def upper_bound_select_well_zone_vars(blk, w, z):
            return blk.select_well_zone[w, z] <= self.select_zone[z]

        # Build remaining constraints based on metric type
        if model_type == "strong":
            getattr(self, "_build_" + metric.metric_type + "_model")(zone_wells)
        elif model_type == "clique":
            self._build_clique_well_pair_model(zone_wells)
        else:
            # Code reaches here only for weak well-pair case
            self._build_weaker_well_pair_model(zone_wells)

    def _build_num_wells_model(self, metric: Metric):
        """Builds constraints to limit number of wells based on zones"""
        self.score = Var(
            domain=NonNegativeReals,
            doc="Efficiency score for this metric",
        )

        cm = self.cluster_model
        scaling_factor = metric.normalization_factor
        efficiencies = {n: min(1, n / scaling_factor) for n in cm.set_num_wells}

        self.calculate_score = Constraint(
            expr=self.score
            == metric.effective_weight
            * sum(n * efficiencies[n] * cm.num_wells_var[n] for n in cm.set_num_wells)
        )

    def _build_num_unique_owners_model(self):
        """Builds constraints to limit number of unique owners based on zones"""
        raise NotImplementedError("This metric is not supported currently.")

    def _build_well_based_model(self, zone_wells: pd.Series):
        """
        Builds constraints to eliminate wells based on zones for well-based metrics
        """
        # suppose that well w is located in zone z, then it can not be selected if
        # any of the prior zones is selected. So, we need
        # w . zone_1 = w . zone_2 = ... = w . zone_{z-1} = 0
        starting_zone = min(self.set_zones)
        for well, zone in zone_wells.items():
            for z in range(starting_zone, zone):
                if z not in self.set_zones:
                    continue

                self.select_well_zone[well, z].fix(0)

    def _build_well_pair_model(self, zone_wells: pd.Series):
        reject_well_pairs = []
        for zone in self.set_zones:
            well_pairs_out_of_zone = zone_wells[zone_wells > zone].index
            reject_well_pairs += [(zone, *wp) for wp in well_pairs_out_of_zone]

        @self.Constraint(reject_well_pairs)
        def eliminate_well_pairs(blk, z, w1, w2):
            return (
                blk.select_well_zone[w1, z] + blk.select_well_zone[w2, z]
                <= blk.select_zone[z]
            )

    def _build_weaker_well_based_model(self, zone_wells: pd.Series):
        cm = self.cluster_model

        @self.Constraint(self.set_zones)
        def acceptable_wells(blk, z):
            allowed_wells = zone_wells[zone_wells <= z].index
            if len(allowed_wells) == len(zone_wells):
                # All wells can be selected, so no constraint needed
                return Constraint.Skip

            return sum(
                n * blk.num_wells_var_zone[n, z] for n in cm.set_num_wells
            ) <= sum(cm.select_well[w] for w in allowed_wells)

        # @self.Constraint(self.set_zones)
        # def eliminate_wells(blk, z):
        #     reject_wells = zone_wells[zone_wells > z].index

        #     if len(reject_wells) == 0:
        #         return Constraint.Skip

        #     return sum(cm.select_well[w] for w in reject_wells) <= len(reject_wells) * (
        #         cm.select_cluster - blk.select_zone[z]
        #     )

    @staticmethod
    def construct_zone_matrix(zone_wells: pd.Series):
        """Unstack the "zone vector" for well pair metrics, and returns it
        as a DataFrame.

        Parameters
        ----------
        zone_wells : pd.Series
            Series containing zone information of all well pairs in the
            cluster. Index -> Well pair, and values -> zone number.

        Returns
        -------
        pd.DataFrame
            Matrix/DataFrame containing zone information
        """
        zone_matrix = zone_wells.unstack()
        zone_matrix.insert(loc=0, column=zone_matrix.index[0], value=0)
        zone_matrix.loc[zone_matrix.columns[-1]] = [0] * zone_matrix.shape[1]
        zone_matrix = zone_matrix.fillna(0)
        return (zone_matrix + zone_matrix.transpose()).astype(int)

    def _build_weaker_well_pair_model(self, zone_wells: pd.Series):
        """
        Builds constraints to eliminate well pairs based on zones for
        well pair-based metrics
        """
        cm = self.cluster_model
        eliminate_well_pairs = {}

        for zone in self.set_zones:
            well_pairs_outside_zone = zone_wells[zone_wells > zone].index
            if len(well_pairs_outside_zone) > 0:
                eliminate_well_pairs[zone] = defaultdict(list)
                for w1, w2 in well_pairs_outside_zone:
                    eliminate_well_pairs[zone][w1].append(w2)

        @self.Constraint(cm.set_wells, self.set_zones)
        def suppress_wells_rlt_1(blk, w, z):
            if z not in eliminate_well_pairs or w not in eliminate_well_pairs[z]:
                return Constraint.Skip

            return sum(
                blk.select_well_zone[v, z] for v in eliminate_well_pairs[z][w]
            ) <= len(eliminate_well_pairs[z][w]) * (
                blk.select_zone[z] - blk.select_well_zone[w, z]
            )

        # zone_matrix = self.construct_zone_matrix(zone_wells)

        # @self.Constraint(cm.set_wells, self.set_zones)
        # def suppress_wells_rlt_1(blk, w, z):
        #     wells_outside_zone = zone_matrix[zone_matrix[w] > z].index
        #     if len(wells_outside_zone) == 0:
        #         # All wells pairs are within zone <= z
        #         return Constraint.Skip

        #     return sum(blk.select_well_zone[v, z] for v in wells_outside_zone) <= len(
        #         wells_outside_zone
        #     ) * (blk.select_zone[z] - blk.select_well_zone[w, z])

        # @self.Constraint(cm.set_wells, self.set_zones)
        # def zone_based_num_wells_var_bound(blk, w, z):
        #     wells_in_zone = zone_matrix[zone_matrix[w] <= z].index
        #     if len(wells_in_zone) == len(cm.set_wells):
        #         # All wells pairs are within zone <= z
        #         return Constraint.Skip

        #     return sum(
        #         blk.num_wells_var_zone[n, z]
        #         for n in range(len(wells_in_zone) + 1, max(cm.set_num_wells) + 1)
        #     ) <= (blk.select_zone[z] - blk.select_well_zone[w, z])

        # @self.Constraint(cm.set_wells, self.set_zones)
        # def suppress_wells_rlt_2(blk, w, z):
        #     wells_outside_zone = zone_matrix[zone_matrix[w] > z].index
        #     if len(wells_outside_zone) == 0:
        #         # All wells pairs are within zone <= z
        #         return Constraint.Skip

        #     return sum(
        #         cm.select_well[v] - blk.select_well_zone[v, z]
        #         for v in wells_outside_zone
        #     ) <= len(wells_outside_zone) * (cm.select_cluster - blk.select_zone[z])

    @staticmethod
    def get_cliques(zone_wells: list, cut_level: int = 1):
        """Identifies maximal cliques for a given graph

        Parameters
        ----------
        zone_wells : pd.Series
            List of edges in the graph
        """
        graph = nx.Graph()
        graph.add_edges_from(zone_wells)
        cliques = []
        set_well_pairs = set(zone_wells)

        start_time = time.time()
        has_time_out = False
        for cq in nx.find_cliques(graph):
            cliques.append(cq)

            if time.time() - start_time > 30.0:
                LOGGER.warning(
                    "Entire set of cliques could not be generated within time limit"
                )
                has_time_out = True
                break

        if has_time_out or len(cliques) > 5 * len(zone_wells):
            LOGGER.warning(
                f"Time out: {has_time_out}. Number of cliques is significantly larger "
                f"than the number of edges. \n\tUsing edges instead of cliques."
            )
            return list(zone_wells)

        if cut_level == 1:
            if len(cliques) <= 1.1 * len(zone_wells):
                LOGGER.info("Using cliques for this zone")
                return cliques

            LOGGER.info("Using edge instead of cliques.")
            return list(zone_wells)

        # All cliques were enumerated within time limit, and the size is clique set is
        # at most five times the size of zone_wells
        if len(cliques) <= len(zone_wells):
            # In this case, we can use all cliques to eliminate well pairs
            LOGGER.info(
                "Cardinality of cliques < cardinality of edges, so using all cliques."
            )
            return cliques

        # Sort the cliques in descending order of their size
        LOGGER.info("Number of cliques obtained is greater than number of edges.")
        cliques = sorted(cliques, key=len, reverse=True)
        cutoff_index = {len(cq): index for index, cq in enumerate(cliques)}

        if len(cutoff_index) == 1 or len(cliques) <= 1.5 * len(zone_wells):
            # Even though it increases model size, we still use all the cliques
            LOGGER.info(f"Clique sizes: {cutoff_index}. Using all cliques.")
            return cliques

        # Remove cliques of smaller sizes and add missing edges
        for clique_size in range(min(cutoff_index), max(cutoff_index)):
            if clique_size not in cutoff_index:
                # Intermediate clique size may not be present.
                continue

            LOGGER.warning(f"Eliminating cliques of size <= {clique_size}")
            cliques = cliques[: cutoff_index[clique_size + 1] + 1]

            LOGGER.info("Computing missing edges")
            covered_edges = {
                tuple(sorted(e))
                for sg in cliques
                for e in nx.complete_graph(sg).edges()
            }
            missing_edges = list(set_well_pairs - covered_edges)

            if len(cliques) + len(missing_edges) <= len(zone_wells):
                LOGGER.info(
                    "Identified a few cliques that reduce the number of constraints"
                )
                break

        LOGGER.info(
            f"Number of well pairs: {len(zone_wells)}. "
            f"Number of cliques: {len(cliques) + len(missing_edges)}"
        )
        return cliques + missing_edges

    def _build_clique_well_pair_model(self, zone_wells: pd.Series):
        clique_cuts = {}
        for zone in self.set_zones:
            well_pairs_outside_zone = zone_wells[zone_wells > zone].index
            if len(well_pairs_outside_zone) > 0:
                LOGGER.info(
                    f"Constructing cliques for cluster {self.cluster_model.index()} "
                    f"and zone {zone}"
                )
                # clique_cuts[zone] = self.get_cliques(well_pairs_outside_zone)
                clique_cuts[zone] = ForbiddenWellPairGraph(
                    zone_wells=well_pairs_outside_zone
                ).cliques

        clique_cut_set = [
            (zone, k) for zone, cq in clique_cuts.items() for k in range(len(cq))
        ]

        @self.Constraint(clique_cut_set)
        def eliminate_cliques(blk, z, k):
            return (
                sum(blk.select_well_zone[v, z] for v in clique_cuts[z][k])
                <= blk.select_zone[z]
            )


def build_cluster_efficiency_model(eff_blk):
    """
    Builds efficiency model for each cluster

    Parameters
    ----------
    cm : ClusterBlock
        Cluster model object
    """
    # # For reference, this is the model Hierarchy
    # PluggingCampaignModel/Pyomo ConcreteModel
    #     |__ClusterBlock
    #         |__EfficiencyBlock
    #             |__ZoneFormulationBlock

    # OptModelInputs's config object that contains zone information
    cm = eff_blk.parent_block()  # cluster model block
    pm = cm.parent_block()  # Plugging campaign model/ConcreteModel
    wd = pm.model_inputs.config.well_data  # WellData object
    eff_metrics = wd.config.efficiency_metrics
    list_wells = list(cm.set_wells)  # List of wells in this cluster
    eff_blk.zone_wells = pd.DataFrame(index=list_wells)

    pairwise_metrics = pm.model_inputs.pairwise_metrics[cm.index()]
    if pairwise_metrics is not None:
        cm.set_well_pairs = Set(initialize=pairwise_metrics.index.to_list())
        # Creating a map to determine the maximum number of wells we can have
        # based on the number of well pairs selected
        eff_blk.num_well_pairs_num_wells_map = {
            round(i * (i - 1) / 2 + j): i
            for i in range(1, len(cm.set_wells))
            for j in range(i)
        }
        eff_blk.num_well_pairs_num_wells_map[
            len(eff_blk.num_well_pairs_num_wells_map)
        ] = len(cm.set_wells)

    for metric in eff_metrics.selected_metrics:
        # Collect information on wells belonging to different zones
        if metric.metric_type == "well_based":
            data = wd.data.loc[list_wells, metric.data_col_name]
            zone_data = pd.cut(
                data,
                bins=metric.zone_data.points,
                labels=metric.zone_data.zones,
                include_lowest=True,
                precision=4,
            )
            eff_blk.zone_wells[metric.name] = zone_data  #  Storing zone data
            model_type = pm.model_inputs.config.zone_well_based_constraint_type

        elif metric.metric_type == "well_pair":
            data = pm.model_inputs.pairwise_metrics[cm.index()][metric.name]
            zone_data = pd.cut(
                data,
                bins=metric.zone_data.points,
                labels=metric.zone_data.zones,
                include_lowest=True,
                precision=4,
            )
            pm.model_inputs.pairwise_metrics[cm.index()][
                metric.name + "_zones"
            ] = zone_data  # Storing zone data for reference
            model_type = pm.model_inputs.config.zone_well_pair_constraint_type

        else:
            zone_data = pd.Series([0, 0, 0])  # Dummy vector
            model_type = "none"

        # Raise an error if there is a well that is not assigned to
        # any of the zones.
        if zone_data.isnull().any():
            raise ValueError(
                f"Failed to assign some wells to specified zones for metric {metric.name}"
                f" in cluster {cm.index()}"
            )

        # pylint: disable = undefined-variable
        setattr(
            eff_blk,
            metric.name,
            ZoneFormulationBlock(
                zone_wells=zone_data, metric=metric, model_type=model_type
            ),
        )
