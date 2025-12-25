#!/usr/bin/env python3
"""
aco_routing_fixed.py

Updated to accept column names:
- nodes CSV: node_id, s_ms, r_node
- edges CSV: src, dst, capacity_mbps, delay_ms, r_link
- demand CSV: src, dst, demand_mbps

Also accepts some common alternative column names.

Requirements:
    pip install pandas networkx numpy tqdm

Usage:
    python aco_routing_fixed.py --nodes NodeData.csv --edges EdgeData.csv --demand DemandData.csv --out results.csv
"""

import argparse
import csv
import math
import random
from collections import defaultdict
from tqdm import trange
import pandas as pd
import networkx as nx
import numpy as np
import time

EPS = 1e-12

# Helpers for column mapping (robust to slight name differences)

def choose_col(df, candidates):
    """Return first candidate that exists in df.columns, else raise KeyError."""
    for c in candidates:
        if c in df.columns:
            return c
    raise KeyError(f"None of the expected columns found. Expected one of: {candidates}. Found columns: {list(df.columns)}")


# Utilities: load CSV -> dataframes

def load_data(nodes_file, edges_file, demand_file):
    nodes_df = pd.read_csv(nodes_file, sep=';')
    edges_df = pd.read_csv(edges_file, sep=';')
    demand_df = pd.read_csv(demand_file, sep=';')

    return nodes_df, edges_df, demand_df

def to_float(value, default=1.0):
    if pd.isna(value) or value == "":
        return default
    try:
        # إذا كان النص يحتوي على فاصلة مثل "0,98" استبدلها بنقطة
        val_str = str(value).replace(',', '.').strip()
        return float(val_str)
    except (ValueError, TypeError):
        return default



# Build graph with robust column lookup

def build_graph(nodes_df, edges_df):
    G = nx.Graph()

    # Node column names (accept alternatives)
    node_id_col = choose_col(nodes_df, ['node_id', 'node-id', 'id', 'nid'])
    proc_col = choose_col(nodes_df, ['s_ms', 's-ms', 'processing_delay_ms', 'processing_delay', 'proc_ms'])
    rnode_col = choose_col(nodes_df, ['r_node', 'r-node', 'node_reliability', 'reliability_node'])

    # Edge column names (accept alternatives)
    src_col = choose_col(edges_df, ['src', 'source'])
    dst_col = choose_col(edges_df, ['dst', 'target', 'dest'])
    cap_col = choose_col(edges_df, ['capacity_mbps', 'capacity-r', 'capacity', 'bandwidth_mbps', 'bandwidth'])
    delay_col = choose_col(edges_df, ['delay_ms', 'dely-ms', 'delay-ms', 'delay', 'link_delay_ms'])
    rlink_col = choose_col(edges_df, ['r_link', 'r-link', 'link_reliability', 'reliability_link'])

    # add nodes (
    for _, r in nodes_df.iterrows():
        nid = r[node_id_col]
      
        proc = to_float(r.get(proc_col), default=0.0)
        nrel = to_float(r.get(rnode_col), default=1.0)
        
        G.add_node(nid,
                   processing_delay_ms=proc,
                   node_reliability=nrel)

    # add edges 
    for _, r in edges_df.iterrows():
        src = r[src_col]
        dst = r[dst_col]
        cap = to_float(r.get(cap_col), default=100.0)
        dl  = to_float(r.get(delay_col), default=0.0)
        lrel = to_float(r.get(rlink_col), default=1.0)

        G.add_edge(src, dst,
                   bandwidth_mbps=cap,
                   link_delay_ms=dl,
                   link_reliability=lrel)
    return G


# Metric calculations for a path P (list of nodes)

def compute_metrics_for_path(G, path):
    total_delay = 0
    reliability_cost = 0
    resource_cost = 0
    EPS = 1e-12
    
    start_node = path[0]
    end_node = path[-1]

    for node in path:
        n_data = G.nodes[node]
        n_rel = float(n_data.get('node_reliability', 1.0))
        reliability_cost += -math.log(max(n_rel, EPS))
        
        if node != start_node and node != end_node:
            n_delay = float(n_data.get('processing_delay_ms', 0.0))
            total_delay += n_delay

    for u, v in zip(path[:-1], path[1:]):
        e = G.edges[u, v]
        total_delay += float(e.get('link_delay_ms', 0.0))
        
        l_rel = float(e.get('link_reliability', 1.0))
        reliability_cost += -math.log(max(l_rel, EPS))
        
        bw = float(e.get('bandwidth_mbps', 1.0))
        resource_cost += (1.0 / max(bw, EPS))

    return total_delay, reliability_cost, resource_cost


# edge_cost used in ACO heuristic

def edge_cost(G, u, v, w_delay, w_rel, w_res):
    e = G.edges[u, v]
    delay = float(e.get('link_delay_ms', 0.0))
    rel_cost = -math.log(max(float(e.get('link_reliability', 1.0)), EPS))
    bw = float(e.get('bandwidth_mbps', 1.0))
    res_cost = 1.0 / (bw + EPS)
    
    return w_delay * delay + w_rel * rel_cost + w_res * res_cost



class ACO_Router:
    def __init__(self, G, demand_mbps, N_ants=10, rho=0.1, alpha=1.0, beta=2.0, w_delay=1/3, w_rel=1/3, w_res=1/3, max_iterations=100):
        self.demand_mbps = demand_mbps 
        self.G = G  # NetworkX Graph
        self.N_ants = N_ants  # Number of ants (NP)
        self.rho = rho  # Evaporation rate (ρ)
        self.alpha = alpha  # Pheromone importance (α)
        self.beta = beta  # Heuristic importance (β)
        self.max_iterations = max_iterations
        
        # Optimization Weights (for TotalCost)
        self.w_delay = w_delay
        self.w_rel = w_rel
        self.w_res = w_res
        
        # Initialize Pheromone on all Edges
        self._initialize_pheromone()

    def _initialize_pheromone(self):
        """Initialize Pheromone (τ) on all edges."""
        avg_cost_estimate = (self.w_delay * 10.0 +  # Avg delay ~10ms
                             self.w_rel * -math.log(0.97) +  # Avg reliability cost
                             self.w_res * 1.0/0.5) # Avg resource cost 1/(500mbps/1000)
        
        # Set a safe initial value, tau_0.
        # It's common to use a value based on a greedy path cost, but we use a simple average here.
        tau_0 = 1.0 / (len(self.G.nodes) * avg_cost_estimate + EPS) 

        for u, v in self.G.edges:
            self.G.edges[u, v]['pheromone'] = tau_0
            
    def _heuristic_info(self, u, v):
        """
        Calculate the Heuristic information (η) for an edge (u, v).
        
        Heuristic info should be based on the cost of the edge (u,v). Since we minimize cost, 
        we use the inverse of the cost.
        """
        # Calculate the edge cost based on current weights
        cost = edge_cost(self.G, u, v, self.w_delay, self.w_rel, self.w_res)
        
        # Heuristic (η): Inverse of cost (to maximize selection probability for low-cost edges)
        return 1.0 / (cost + EPS)

   
    def _select_next_node(self, current_node, visited_nodes):
        possible_neighbors = [
            v for v in self.G.neighbors(current_node) 
            if v not in visited_nodes and self.G.edges[current_node, v]['bandwidth_mbps'] >= self.demand_mbps
        ]

        if not possible_neighbors:
            return None 

        selection_powers = []
        for v in possible_neighbors:
            tau = self.G.edges[current_node, v]['pheromone']
            eta = self._heuristic_info(current_node, v)
            selection_power = (tau**self.alpha) * (eta**self.beta)
            selection_powers.append(selection_power)

        total_sum = sum(selection_powers)
        if total_sum <= EPS:
            probabilities = [1.0 / len(possible_neighbors)] * len(possible_neighbors)
        else:
            probabilities = [p / total_sum for p in selection_powers]
            probabilities = np.array(probabilities)
            probabilities /= probabilities.sum() 
        
        next_node = np.random.choice(possible_neighbors, p=probabilities)
        return next_node
    
    def _construct_path(self, start_node, end_node):
        
        path = [start_node]
        visited = {start_node}
        current_node = start_node
        
        # Max path length to prevent infinite loop (e.g., max number of nodes)
        max_len = len(self.G.nodes) 

        while current_node != end_node and len(path) < max_len:
            next_node = self._select_next_node(current_node, visited)
            
            if next_node is None:
                # Ant is stuck or hit a dead end, path failed
                return None 
            
            path.append(next_node)
            visited.add(next_node)
            current_node = next_node
            
        return path if current_node == end_node else None

    def _update_pheromone(self, best_path, best_cost):
        """
        Apply Pheromone Evaporation and Deposit.
        Only the best path (Elitism) deposits pheromone.
        """
        # 1. Evaporation: Apply to all edges
        for u, v in self.G.edges:
            old_tau = self.G.edges[u, v]['pheromone']
            # New_tau = (1 - ρ) * Old_tau
            self.G.edges[u, v]['pheromone'] = (1.0 - self.rho) * old_tau

        # 2. Deposit: Apply only to edges in the best path
        if best_path and best_cost > 0:
            # Pheromone deposit (Δτ): proportional to 1 / TotalCost(P)
            # Higher cost (worse path) means less deposit.
            delta_tau = 1.0 / best_cost 
            
            for u, v in zip(best_path[:-1], best_path[1:]):
                current_tau = self.G.edges[u, v]['pheromone']
                # New_tau = Current_tau + Δτ
                self.G.edges[u, v]['pheromone'] = current_tau + delta_tau
                
    def find_best_path(self, start_node, end_node):
        """
        Main ACO loop.
        """
        global_best_path = None
        global_best_cost = float('inf')

        # Use trange for a nice progress bar
        for iteration in trange(self.max_iterations, desc="ACO Iterations"):
            iteration_best_path = None
            iteration_best_cost = float('inf')
            
            paths = []
            
            # N_ants (K) ants generate N_ants new solutions
            for _ in range(self.N_ants):
                path = self._construct_path(start_node, end_node)
                
                if path:
                    # Calculate the TotalCost (Fitness) for the found path
                    delay, rel_cost, res_cost = compute_metrics_for_path(self.G, path)
                    
                    total_cost = (self.w_delay * delay + 
                                  self.w_rel * rel_cost + 
                                  self.w_res * res_cost)
                    
                    paths.append((path, total_cost))
                    
                    # Update iteration best
                    if total_cost < iteration_best_cost:
                        iteration_best_cost = total_cost
                        iteration_best_path = path

            # Update Global Best Path
            if iteration_best_cost < global_best_cost:
                global_best_cost = iteration_best_cost
                global_best_path = iteration_best_path
            
            # Apply Pheromone Update (using the best path found in this iteration or global best)
            # We will use the global best path for elitism
            self._update_pheromone(global_best_path, global_best_cost)

        return global_best_path, global_best_cost


def run_aco_for_demand(G, start_node, end_node, demand_mbps, w_delay, w_rel, w_res):
    """Initializes and runs ACO for a single S-D pair."""
    if start_node not in G.nodes or end_node not in G.nodes:
        print(f" Warning: Demand pair ({start_node} -> {end_node}) skipped.")
        return None

    aco_router = ACO_Router(G, 
                        demand_mbps=demand_mbps, 
                        N_ants=20, 
                        max_iterations=500, 
                        w_delay=w_delay, 
                        w_rel=w_rel, 
                        w_res=w_res)

    print(f"\n--- Starting ACO Search: S={start_node}, D={end_node} (Weights: D={w_delay:.2f}, R={w_rel:.2f}, C={w_res:.2f}) ---")
    start_time = time.time()
    best_path, best_total_cost = aco_router.find_best_path(start_node, end_node)
    end_time = time.time()
    
    result = {
        'S': start_node,
        'D': end_node,
        'Path': None,
        'Total_Cost': float('inf'),
        'Delay_ms': float('inf'),
        'Reliability': 0.0,
        'Resource_Cost': float('inf'),
        'Time_sec': end_time - start_time
    }
    
    if best_path:
        delay, rel_cost, res_cost = compute_metrics_for_path(G, best_path)
        total_reliability = math.exp(-rel_cost) 
        # --- الجزء الجديد لحساب سعة المسار (Bottleneck Bandwidth) ---
        # نأخذ أقل قيمة bandwidth_mbps موجودة بين وصلات المسار المختار
        path_bandwidth = min([G.edges[u, v]['bandwidth_mbps'] 
                              for u, v in zip(best_path[:-1], best_path[1:])])
        formatted_path = ' -> '.join(map(str, best_path))
        
        print(f" ACO Complete for {start_node} -> {end_node}. Time: {result['Time_sec']:.4f} sec.")
        print(f"    Route: {formatted_path}") 
        print(f"    Metrics: Delay={delay:.2f}ms, Rel_Cost={rel_cost:.4f} (Rel={total_reliability:.4f}), Res_Cost={res_cost:.4f}")  
        print(f"    TotalCost: {best_total_cost:.4f}") 
      
        result.update({
            'Path': formatted_path,
            'Total_Cost': best_total_cost,
            'Delay_ms': delay,
            'Reliability': total_reliability,
            'Resource_Cost': res_cost,
            'Path_BW_Mbps': path_bandwidth  # تخزين القيمة هنا
        })
    else:
        print(f" ❌ ACO Failed to find a valid path for {start_node} -> {end_node}.")

    return result

def main_batch_processing(nodes_file, edges_file, demand_file, w_delay, w_rel, w_res, demand_idx=None):
    nodes_df, edges_df, demand_df = load_data(nodes_file, edges_file, demand_file)

    if demand_idx is not None:
        if 0 <= demand_idx < len(demand_df):
            demand_df = demand_df.iloc[[demand_idx]] # اختيار سطر واحد فقط
            print(f" Running specific demand at index {demand_idx} for 5 iterations.")
        else:
            print(f"❌ Error: demand-idx {demand_idx} is out of range.")
            return []
    G = build_graph(nodes_df, edges_df)
    
    all_results = []
    all_stats = [] 
    
    src_col = choose_col(demand_df, ['src', 'source', 'start_node', 'S'])
    dst_col = choose_col(demand_df, ['dst', 'target', 'end_node', 'D'])
    demand_col = choose_col(demand_df, ['demand_mbps', 'demand', 'bw_required'])
    
    print(f"\n--- Starting Batch ACO Processing (5 Runs per Demand) ---")

    for index, row in demand_df.iterrows():
        start_node = int(row[src_col])
        end_node = int(row[dst_col])
        current_demand = float(row[demand_col])

        if not nx.has_path(G, start_node, end_node):
            print(f"Path from {start_node} to {end_node}: ❌ NO PHYSICAL PATH.") 
            continue  
        
        # تنفيذ 5 تكرارات لكل طلب (متطلب المشروع)
        individual_costs = []
        individual_times = []
        best_result_for_this_demand = None
        
        for i in range(5):
            result = run_aco_for_demand(G, start_node, end_node, current_demand, w_delay, w_rel, w_res)
            if result['Path'] is not None:
                individual_costs.append(result['Total_Cost'])
                individual_times.append(result['Time_sec'])
                all_results.append(result)
                # الاحتفاظ بأفضل نتيجة لعرضها في الجدول النهائي
                if best_result_for_this_demand is None or result['Total_Cost'] < best_result_for_this_demand['Total_Cost']:
                    best_result_for_this_demand = result

        # حساب الإحصاءات إذا وُجدت نتائج ناجحة
        if individual_costs:
            all_stats.append({
                'S': start_node,
                'D': end_node,
                'Avg_Cost': np.mean(individual_costs),
                'Std_Dev': np.std(individual_costs),
                'Best_Cost': np.min(individual_costs),
                'Worst_Cost': np.max(individual_costs),
                'Avg_Time': np.mean(individual_times)
            })

    print("\n--- 📊 Project Statistical Report (5 Iterations Summary) ---")
    stats_df = pd.DataFrame(all_stats)
    # تقريب الأرقام لسهولة القراءة في التقرير
    print(stats_df.round(4).to_string(index=False))
    
    return all_results

if __name__ == '__main__':
    
   
    parser = argparse.ArgumentParser(description="Batch Ant Colony Optimization for Multi-Objective QoS Routing across all demands in a file.")

    # Arguments for Optimization Weights (W_delay, W_rel, W_res)
    parser.add_argument('--wd', type=float, default=0.33, help="Weight for Delay Minimization (W_delay). Default: 0.33")
    parser.add_argument('--wr', type=float, default=0.33, help="Weight for Reliability Maximization (W_reliability). Default: 0.33")
    parser.add_argument('--wc', type=float, default=0.34, help="Weight for Resource Cost Minimization (W_resource). Default: 0.34")

    # Arguments for Data Files
    parser.add_argument('--nodes-file', type=str, default='NodeData.csv', help="...")
    parser.add_argument('--edges-file', type=str, default='EdgeData.csv', help="...")
    parser.add_argument('--demand-file', type=str, default='DemandData.csv', help="...")
    parser.add_argument('--demand-idx', type=int, default=None, help="Index of a specific demand to run (optional).")
    
    args = parser.parse_args()

    # Call the new batch processing function
    main_batch_processing(nodes_file=args.nodes_file,
                          edges_file=args.edges_file,
                          demand_file=args.demand_file,
                          w_delay=args.wd,
                          w_rel=args.wr,
                          w_res=args.wc,
                          demand_idx=args.demand_idx) 