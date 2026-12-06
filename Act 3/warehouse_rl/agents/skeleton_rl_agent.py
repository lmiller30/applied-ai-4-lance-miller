#!/usr/bin/env python3
"""
Skeleton Optimization Agent - Template for students to implement optimization algorithms

IMPORTANT: This is NOT an RL agent - it's a template for 
students to implement their own optimization algorithms (greedy, Hungarian, etc.)

This agent currently makes terrible decisions:
- Random staffing decisions
- No layout optimization 
- Ignores order priorities
- No intelligent assignment logic

Students should replace the naive methods with proper optimization algorithms.
"""

import numpy as np
from typing import Dict, Optional
from .standardized_agents import BaselineAgent

class SkeletonOptimizationAgent(BaselineAgent):
    """
    Template for students to implement their own optimization algorithms.
    
    Students should replace the naive methods with:
    - Economic models for staffing decisions
    - Hungarian algorithm for order assignment  
    - Greedy search for layout optimization
    - Multi-objective optimization techniques
    """
    
    def __init__(self, env):
        super().__init__(env)
        self.name = "StudentOptimization"
        
        # Enable unlimited hiring for true economic optimization
        self.env._unlimited_hiring = True
        
        # Students can add their own state tracking here
        self.performance_metrics = []
        self.decision_history = []
        
        # Students can add algorithm parameters here
        # Example: Hungarian algorithm matrices, greedy search parameters, etc.
        self.staffing_parameters = {
            'hire_threshold_ratio': 3.0,
            'fire_threshold_ratio': 2.0,
            'profit_threshold': 0
        }
        
        # Students can implement adaptive parameters that change based on performance
        self.adaptive_optimization_enabled = False
        
    def reset(self):
        """Reset agent state - students should expand this"""
        self.action_history = []
        self.reward_history = []
        # TODO: Reset any neural network states, replay buffers, etc.
    
    def get_action(self, observation: Dict) -> Dict:
        """
        Generate action based on observation.
        Current implementation is intentionally terrible - students should improve!
        """
        
        # Extract basic info from observation
        current_timestep = observation['time'][0]
        financial_state = observation['financial']  # [profit, revenue, costs, burn_rate]
        queue_info = observation['order_queue']
        employee_info = observation['employees']
        
        action = {
            'staffing_action': self._get_naive_staffing_action(financial_state, employee_info),
            'layout_swap': self._get_naive_layout_action(current_timestep),
            'order_assignments': self._get_naive_order_assignments(queue_info, employee_info)
        }
        
        # TODO: Students should implement proper action recording for optimization
        self.action_history.append(action.copy())
        
        return action
    
    def _get_naive_staffing_action(self, financial_state, employee_info) -> int:
        """
        WEEK 2 STEP 1: Staffing decisions - students should improve this!
        
        Current problems:
        - Ignores queue length and workload
        - Random decisions regardless of profit
        - No consideration of employee efficiency
        """
        
        # TODO WEEK 2 STEP 1: Students should implement intelligent staffing logic
        # Current approach: Make random decisions based on "vibes"
        
        current_profit = financial_state[0]
        num_employees = np.sum(employee_info[:, 0] > 0)  # Count active employees
        
        # Terrible logic: Random decisions with slight bias
        # BUT: Hire managers more frequently so layout optimization can work
        has_manager = np.any(employee_info[:, 5] == 1)  # Check if we have a manager
        
        if np.random.random() < 0.3:  # 30% chance to hire
            if num_employees < 20:  # Don't go completely overboard
                return 1  # Hire worker
        elif np.random.random() < 0.1:  # 10% chance to fire
            if num_employees > 1:  # Don't fire everyone
                return 2  # Fire worker
        elif np.random.random() < 0.2:  # 20% chance to hire manager (increased from 5%)
            if not has_manager or num_employees > 10:  # Hire manager if we don't have one, or if we have lots of workers
                return 3  # Hire manager
        
        return 0  # No action
    
    def _get_naive_layout_action(self, current_timestep) -> list:
        """
        Greedy warehouse layout optimization.

        The objective is to reduce frequency-weighted walking distance to the
        nearest truck bay while also bringing frequently co-ordered items
        closer together. Only valid storage-to-storage swaps are considered.
        """
        grid = self.env.warehouse_grid

        # Layout changes consume manager time, so avoid proposing swaps unless
        # an idle manager is available and the order queue is not overloaded.
        if current_timestep < 100 or current_timestep % 100 != 0:
            return [0, 0]
        manager = self.env._get_manager() if hasattr(self.env, "_get_manager") else None
        if manager is None or getattr(getattr(manager, "state", None), "name", "") != "IDLE":
            return [0, 0]
        if len(getattr(self.env.order_queue, "orders", [])) > 12:
            return [0, 0]

        frequencies = np.asarray(grid.item_access_frequency, dtype=float)
        active = frequencies[frequencies > 0]
        if active.size == 0:
            return [0, 0]

        # The top quartile are the hot items. Do not waste moves on items that
        # have not yet accumulated meaningful access history.
        hot_cutoff = float(np.percentile(active, 75))
        hot_items = set(np.flatnonzero(frequencies >= hot_cutoff).tolist())
        if not hot_items:
            return [0, 0]

        delivery_positions = list(getattr(grid, "truck_bay_positions", []))
        if not delivery_positions:
            delivery_positions = [getattr(grid, "packing_station", (grid.width - 1, grid.height // 2))]

        storage_mask = np.asarray(grid.cell_types) == 1
        item_grid = np.asarray(grid.item_grid)
        storage_positions = [
            (x, y) for y in range(grid.height) for x in range(grid.width)
            if storage_mask[y, x]
        ]
        if len(storage_positions) < 2:
            return [0, 0]

        # Cache current locations for the co-occurrence objective.
        item_locations = {}
        for y in range(grid.height):
            for x in range(grid.width):
                item = int(item_grid[y, x])
                if item >= 0:
                    item_locations.setdefault(item, []).append((x, y))

        def delivery_distance(pos):
            return min(grid.manhattan_distance(pos, bay) for bay in delivery_positions)

        best_gain = 0.5
        best_swap = None

        # Consider moving a hot item toward the truck bay by swapping it with
        # a colder item or an empty storage cell. Score each swap by its
        # frequency-weighted delivery-distance gain plus co-order clustering.
        for source in storage_positions:
            sx, sy = source
            item_a = int(item_grid[sy, sx])
            if item_a not in hot_items:
                continue

            source_delivery = delivery_distance(source)
            if source_delivery <= 3:
                continue

            for target in storage_positions:
                if target == source:
                    continue
                tx, ty = target
                item_b = int(item_grid[ty, tx])
                if item_b == item_a:
                    continue

                # Prefer empty or less frequently accessed destination items.
                freq_a = float(frequencies[item_a])
                freq_b = float(frequencies[item_b]) if 0 <= item_b < len(frequencies) else 0.0
                if item_b >= 0 and freq_b > freq_a:
                    continue

                target_delivery = delivery_distance(target)
                if target_delivery >= source_delivery:
                    continue

                gain = freq_a * (source_delivery - target_delivery)
                if item_b >= 0:
                    gain += freq_b * (target_delivery - source_delivery)

                # Account for pairwise order affinity. A swap is valuable when
                # it reduces the distance between an item and its frequent
                # co-order partners.
                for other_item, locations in item_locations.items():
                    if other_item in (item_a, item_b) or not locations:
                        continue
                    affinity_a = float(grid.item_cooccurrence[item_a, other_item])
                    if affinity_a:
                        partner_distance = min(
                            grid.manhattan_distance(source, p) for p in locations
                        )
                        new_partner_distance = min(
                            grid.manhattan_distance(target, p) for p in locations
                        )
                        gain += 0.25 * affinity_a * (partner_distance - new_partner_distance)

                    if item_b >= 0 and item_b < grid.num_item_types:
                        affinity_b = float(grid.item_cooccurrence[item_b, other_item])
                        if affinity_b:
                            old_distance = min(
                                grid.manhattan_distance(target, p) for p in locations
                            )
                            new_distance = min(
                                grid.manhattan_distance(source, p) for p in locations
                            )
                            gain += 0.25 * affinity_b * (old_distance - new_distance)

                if gain > best_gain:
                    best_gain = gain
                    best_swap = [
                        sy * grid.width + sx,
                        ty * grid.width + tx
                    ]

        return best_swap if best_swap is not None else [0, 0]

    def _get_naive_order_assignments(self, queue_info, employee_info) -> list:
        """
        WEEK 2 STEP 2: Order assignment - students should improve this!
        
        Current problems:
        - Ignores employee locations
        - No consideration of order priority/value
        - Random assignments regardless of efficiency
        - Doesn't check if employees are actually available
        """
        
        # TODO WEEK 2 STEP 2: Students should implement intelligent order assignment
        # Current approach: Random assignments
        
        assignments = [0] * 20  # No assignments by default
        
        # Count how many employees we have (very naive)
        num_employees = int(np.sum(employee_info[:, 0] > 0))
        
        # Randomly assign first few orders to first few employees
        if num_employees > 0:
            for i in range(min(3, num_employees)):  # Only assign 3 orders max
                if np.random.random() < 0.6:  # 60% chance to assign
                    assignments[i] = (i % num_employees) + 1  # Random employee
        
        return assignments
    
    def record_reward(self, reward: float):
        """
        WEEK 3 STEP 1: Reward tracking and learning - students should expand this
        
        TODO WEEK 3 STEP 1: Students should implement:
        - Proper reward tracking
        - Performance analysis
        - Adaptive parameter adjustment
        - Multi-objective optimization
        """
        self.reward_history.append(reward)
        
        # Skeleton optimization - doesn't actually learn anything useful
        if len(self.reward_history) > 10:
            # "Update" weights randomly (this doesn't actually improve performance)
            if reward > 0:
                self.staffing_weights += np.random.randn(4) * 0.01
                self.layout_weights += np.random.randn(3) * 0.01
    
    def should_update_policy(self) -> bool:
        """
        WEEK 3 STEP 2: Policy updates and adaptation - students should improve this
        
        TODO WEEK 3 STEP 2: Students should implement proper update schedules
        """
        return len(self.action_history) % 50 == 0  # Arbitrary update frequency
    
    def get_performance_metrics(self) -> Dict:
        """
        Get agent performance metrics for analysis
        Students can use this to debug their improvements
        """
        if not self.reward_history:
            return {"avg_reward": 0, "total_actions": 0}
        
        return {
            "avg_reward": np.mean(self.reward_history[-100:]),  # Last 100 rewards
            "total_actions": len(self.action_history),
            "exploration_rate": self.exploration_rate,
            "recent_performance": np.mean(self.reward_history[-10:]) if len(self.reward_history) >= 10 else 0
        }


def create_skeleton_optimization_agent(env) -> SkeletonOptimizationAgent:
    """Factory function to create skeleton Optimization agent"""
    return SkeletonOptimizationAgent(env)


# TODO: Students should implement these advanced components:

class StudentOptimizationAgent(SkeletonOptimizationAgent):
    """
    Template for students to implement their improved Optimization agent
    
    Suggested improvements:
    1. Replace random staffing with demand-based hiring
    2. Implement proper layout optimization using item frequencies
    3. Add distance-based order assignment
    4. Implement basic Q-optimization or policy gradients
    5. Add proper exploration vs exploitation balance
    """
    
    def __init__(self, env):
        super().__init__(env)
        self.name = "StudentOptimization"
        
        # TODO: Students implement these
        # self.q_table = {}
        # self.policy_network = SimpleNeuralNetwork()
        # self.experience_buffer = []
        # self.target_network = None
        
    def _get_improved_staffing_action(self, financial_state, employee_info, queue_info):
        """
        WEEK 2 STEP 1: Students implement intelligent staffing:
        - Hire when queue is growing
        - Fire when queue is empty for extended periods
        - Consider profit margins before hiring
        - Balance managers vs workers
        """
        pass
    
    def _get_improved_layout_action(self, observation):
        """
        WEEK 1 STEP 1: Students implement smart layout optimization:
        - Move frequently accessed items closer to delivery
        - Group items that are often ordered together
        - Only optimize when queue is manageable
        - Track swap effectiveness
        """
        pass
    
    def _get_improved_order_assignments(self, queue_info, employee_info):
        """
        WEEK 2 STEP 2: Students implement efficient order assignment:
        - Assign orders to closest available employees
        - Prioritize high-value or urgent orders
        - Consider employee current locations
        - Balance workload across employees
        """
        pass
    
    def learn_from_experience(self, state, action, reward, next_state, done):
        """
        WEEK 3 STEP 3: Students implement multi-objective optimization:
        - Performance trend analysis
        - Adaptive parameter tuning
        - Multi-objective trade-off handling
        - Robust optimization techniques
        """
        pass