import networkx as nx
import numpy as np
import math
import heapq

class TransitNetworkSolver:
    def __init__(self, physical_graph, transit_params):
        self.G = physical_graph
        self.params = transit_params
        
    def compute_travel_time(self, start_node, x_state):
        prior_queue = [(0, start_node, None)]
        min_times = {}
        final_node_times = {start_node: 0} 
        
        while prior_queue:
            current_time, u, active_route = heapq.heappop(prior_queue)
            
            state_key = (u, active_route)
            if state_key in min_times and min_times[state_key] <= current_time:
                continue
            min_times[state_key] = current_time

            if active_route is None:
                if u not in final_node_times or final_node_times[u] > current_time:
                    final_node_times[u] = current_time
            
            if active_route is not None:
                heapq.heappush(prior_queue, (current_time, u, None))
            else:
                for v, edge in self.G[u].items():
                    dist = edge.get('length', 1.0) # remove this defualt later
                    walk_time = (dist / 5.0) * 60 
                    new_time = current_time + walk_time
                    heapq.heappush(prior_queue, (new_time, v, None))
            
            routes = x_state.get('transit_routes', {})
            for route_id, route_info in routes.items():
                stops = route_info['stops']
                
                if u in stops:
                    current_idx = stops.index(u)
                    if current_idx + 1 < len(stops):
                        next_stop = stops[current_idx + 1]
                        
                        r_type = route_info['type']
                        speed = self.params[r_type]['speed']
                        headway = self.params[r_type]['headway']
                        
                        dist = self.G[u].get(next_stop, {}).get('length', 1.0)
                        
                        if active_route == route_id:
                            ride_time = (dist / speed) * 60
                            heapq.heappush(prior_queue, (current_time + ride_time, next_stop, route_id))
                            
                        elif active_route is None:
                            wait_time = headway / 2.0
                            ride_time = (dist / speed) * 60
                            total_cost = wait_time + ride_time
                            heapq.heappush(prior_queue, (current_time + total_cost, next_stop, route_id))
                            
        return final_node_times

class CityLoss:
    def __init__(self, city_graph, weights, constraints, params):
        self.G = city_graph
        self.weights = weights
        self.constraints = constraints
        self.params = params
        self.A_target = self._target()
        
    def _target(self):
        golden_x = {edge: 'protected_bike_lane' for edge in self.G.edges}
        total, _ = self._compute_A(golden_x)
        return total
        
    def calculate_private_travel_time(self, u, v, x_state, user_segment):
        edge_data = self.G.get_edge_data(u, v)
        length = edge_data.get('length', 1.0)

        infra_type = x_state.get((u, v), edge_data.get('infrastructure', 'mixed'))
        
        phi_map = self.params['phi_matrix'].get(infra_type, {})
        phi = phi_map.get(user_segment, 100.0) # Remove the 100 later
        
        if phi >= 100:
            t_bike = float('inf')
        else:
            base_time = (length / self.params['v_bike']) * 60
            t_bike = base_time * phi 
        
        base_speed = edge_data.get('base_speed_car', self.params.get('v_car', 30))
        t_car = (length / base_speed) * 60 + self.params.get('car_delay', 0)

        return t_bike, t_car 

    def _compute_A(self, x_state):
        """
        Calculates System Accessibility AND breaks down performance by mode.
        """
        total_access_score = 0.0
        
        metrics = {
            'A_bike_only': 0.0,    
            'A_transit_only': 0.0, 
            'A_car_only': 0.0,    
            'trips_won_bike': 0,   
            'trips_won_transit': 0 
        }

        transit_solver = TransitNetworkSolver(self.G, self.params.get('transit_params', {})) #remove the {} later

        for i, node_data in self.G.nodes(data=True):
            if 'pop' not in node_data: continue
            
            transit_times = transit_solver.compute_travel_time(i, x_state)
            
            for segment_k, pop_count in node_data['pop'].items():
                if pop_count == 0: continue
                    
                def weight_bike(u, v, d):
                    tb, tc = self.calculate_private_travel_time(u, v, x_state, segment_k)
                    return tb
                
                def weight_car(u, v, d):
                    tb, tc = self.calculate_private_travel_time(u, v, x_state, segment_k)
                    return tc

                bike_times = nx.single_source_dijkstra_path_length(self.G, i, weight=weight_bike)
                car_times = nx.single_source_dijkstra_path_length(self.G, i, weight=weight_car)

                segment_access = 0.0

                for j, dest_data in self.G.nodes(data=True):
                    if 'opportunity' not in dest_data: continue
                    
                    t_bike = bike_times.get(j, float('inf'))
                    t_car = car_times.get(j, float('inf'))
                    t_transit = transit_times.get(j, float('inf'))
                    
                    opp = dest_data['opportunity']
                    if t_bike < 180:
                        metrics['A_bike_only'] += pop_count * opp * math.exp(-self.params['beta'] * t_bike)
                    if t_transit < 180:
                        metrics['A_transit_only'] += pop_count * opp * math.exp(-self.params['beta'] * t_transit)
                    if t_car < 180:
                        metrics['A_car_only'] += pop_count * opp * math.exp(-self.params['beta'] * t_car)

                    t_final = min(t_bike, t_car, t_transit)
                    
                    if t_final < 180:
                        if t_final == t_bike: metrics['trips_won_bike'] += 1
                        elif t_final == t_transit: metrics['trips_won_transit'] += 1
                        
                        decay = math.exp(-self.params['beta'] * t_final)
                        segment_access += dest_data['opportunity'] * decay
                
                total_access_score += pop_count * segment_access
                
        return total_access_score, metrics

    def loss_function(self, x_state):
        c_deploy = 0.0
        s_risk = 0.0
        
        for key, val in x_state.items():
            if key == 'transit_routes': continue
            if isinstance(key, tuple):
                u, v = key
                length = self.G[u][v].get('length', 1.0) #Remove the 1.0 and the 0.0 later
                cost_per_km = self.params['cost_table'].get(val, 0.0)
                risk_factor = self.params['risk_factors'].get(val, 1.0)
                traffic = self.G[u][v].get('traffic', 1000)
                c_deploy += cost_per_km * length
                s_risk += risk_factor * traffic * length
                
        if c_deploy > self.constraints['budget']:
            return float('inf'), {}, {} 
            
        A_sys, metrics = self._compute_A(x_state)

        norm_cost = c_deploy / self.constraints['budget'] if self.constraints['budget'] > 0 else 0
        norm_access = A_sys / self.A_target if self.A_target > 0 else 0

        J = ((self.weights['w_c'] * norm_cost) + 
             (self.weights['w_r'] * s_risk * 0.00001) - 
             (self.weights['w_a'] * norm_access))
             
        metrics['Score_Bike'] = metrics['A_bike_only'] / self.A_target if self.A_target > 0 else 0
        metrics['Score_Transit'] = metrics['A_transit_only'] / self.A_target if self.A_target > 0 else 0
        metrics['Score_Car'] = metrics['A_car_only'] / self.A_target if self.A_target > 0 else 0

        return J, c_deploy, metrics

# Test Data

G = nx.DiGraph()

G.add_node(0, opportunity=500, pop={ # Dense Suburb
    'strong': 50, 'enthused': 350, 'concerned': 3000, 'noway': 1600
})
G.add_node(1, opportunity=2000, pop={ # Transit Hub
    'strong': 10, 'enthused': 70, 'concerned': 600, 'noway': 320
})
G.add_node(2, opportunity=50000, pop={ # Downtown Core
    'strong': 5, 'enthused': 35, 'concerned': 300, 'noway': 160
})
G.add_node(3, opportunity=200, pop={ # Isolated Estate
    'strong': 20, 'enthused': 140, 'concerned': 1200, 'noway': 640
})
G.add_node(4, opportunity=10000, pop={ # New Tech Park
    'strong': 2, 'enthused': 15, 'concerned': 100, 'noway': 50
})

edges = [
    # 0 <-> 1 (Suburb to Hub): 3km, Busy Arterial
    (0, 1, {'length': 3.0, 'base_speed_car': 45, 'traffic': 5000, 'infrastructure': 'painted_lane'}),
    (1, 0, {'length': 3.0, 'base_speed_car': 45, 'traffic': 5000, 'infrastructure': 'painted_lane'}),

    # 1 <-> 2 (Hub to Downtown): 2km, Gridlock
    (1, 2, {'length': 2.0, 'base_speed_car': 25, 'traffic': 12000, 'infrastructure': 'mixed_traffic'}),
    (2, 1, {'length': 2.0, 'base_speed_car': 25, 'traffic': 12000, 'infrastructure': 'mixed_traffic'}),

    # 3 <-> 1 (Estate to Hub): 5km, Highway-like
    (3, 1, {'length': 5.0, 'base_speed_car': 70, 'traffic': 8000, 'infrastructure': 'sharrow'}),
    (1, 3, {'length': 5.0, 'base_speed_car': 70, 'traffic': 8000, 'infrastructure': 'sharrow'}),
    
    # 1 <-> 4 (Hub to Tech Park): 4km, Stroad
    (1, 4, {'length': 4.0, 'base_speed_car': 50, 'traffic': 4000, 'infrastructure': 'mixed_traffic'}),
    (4, 1, {'length': 4.0, 'base_speed_car': 50, 'traffic': 4000, 'infrastructure': 'mixed_traffic'})
]

for u, v, data in edges:
    G.add_edge(u, v, **data)

params = {
    'beta': 0.1,
    'v_bike': 15.0, 'v_car': 30.0, 'car_delay': 5.0,
    
    'cost_table': {
        'mixed_traffic': 0, 'sharrow': 2000, 'painted_lane': 15000,
        'protected_bike_lane': 250000, 'bus_lane': 100000
    },
    'risk_factors': {
        'mixed_traffic': 1.0, 'sharrow': 0.9, 'painted_lane': 0.6, 'protected_bike_lane': 0.05
    },

    # THE LTS MATRIX: How different groups perceive stress (Time Penalty)
    'phi_matrix': {
        'mixed_traffic': {
            'strong': 1.0, 'enthused': 2.0, 'concerned': 100.0, 'noway': 100.0
        },
        'sharrow': {
            'strong': 1.0, 'enthused': 1.5, 'concerned': 100.0, 'noway': 100.0
        },
        'painted_lane': {
            'strong': 1.0, 'enthused': 1.1, 'concerned': 5.0,   'noway': 100.0
        },
        'protected_bike_lane': {
            'strong': 1.0, 'enthused': 1.0, 'concerned': 1.0,   'noway': 100.0
        }
    },

    'transit_params': {
        'bus': {'speed': 15, 'headway': 15}, # Existing Bus
        'lrt': {'speed': 40, 'headway': 8},  # Existing Light Rail
        'brt': {'speed': 30, 'headway': 10}  # Proposed BRT
    }
}

weights = {'w_c': 1.0, 'w_r': 0.5, 'w_a': 5.0}
constraints = {'budget': 2000000}

model = CityLoss(G, weights, constraints, params)
print("Target Accessibility A*: ", model.A_target)

baseline_x = {
    'transit_routes': {
        1001: {'type': 'lrt', 'stops': [0, 1, 2]}, # The "Red Line"
        1002: {'type': 'bus', 'stops': [1, 4]}     # The "Tech Shuttle"
    }
}

J_base, cost_base, metrics_base = model.loss_function(baseline_x)
print("\n=== BASELINE SCENARIO ===")
print(f"Loss (J): {J_base:.4f}")
print(f"Cost: ${cost_base:,.0f}")
print(f"\nAccessibility Scores:")
print(f"  Bike:    {metrics_base['Score_Bike']:.2%}")
print(f"  Transit: {metrics_base['Score_Transit']:.2%}")
print(f"  Car:     {metrics_base['Score_Car']:.2%}")
print(f"\nTrips Won:")
print(f"  Bike:    {metrics_base['trips_won_bike']}")
print(f"  Transit: {metrics_base['trips_won_transit']}")

proposed_x = baseline_x.copy()
proposed_x.update({
    (0, 1): 'protected_bike_lane',
    (1, 0): 'protected_bike_lane',
})

proposed_x['transit_routes'][1003] = {'type': 'brt', 'stops': [3, 1, 2]} # New BRT Route

J_prop, cost_prop, metrics_prop = model.loss_function(proposed_x)

print("\n=== PROPOSED SCENARIO ===")
print(f"Loss (J): {J_prop:.4f}")
print(f"Cost: ${cost_prop:,.0f}")
print(f"\nAccessibility Scores:")
print(f"  Bike:    {metrics_prop['Score_Bike']:.2%}")
print(f"  Transit: {metrics_prop['Score_Transit']:.2%}")
print(f"  Car:     {metrics_prop['Score_Car']:.2%}")
print(f"\nTrips Won:")
print(f"  Bike:    {metrics_prop['trips_won_bike']}")
print(f"  Transit: {metrics_prop['trips_won_transit']}")

print(f"\n=== IMPROVEMENTS ===")
print(f"Loss Change: {J_prop - J_base:+.4f} ({'better' if J_prop < J_base else 'worse'})")
print(f"Bike Score: {(metrics_prop['Score_Bike'] - metrics_base['Score_Bike']):.2%} change")
print(f"Transit Score: {(metrics_prop['Score_Transit'] - metrics_base['Score_Transit']):.2%} change")