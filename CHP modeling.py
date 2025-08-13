import numpy as np
import matplotlib.pyplot as plt
from CoolProp.CoolProp import PropsSI
import pandas as pd

class CHPSystem:
    def __init__(self):
        # System constants
        self.P_boiler = 10.0e6  # Pa (10 MPa)
        self.T_boiler = 550.0 + 273.15  # K (550°C)
        self.P_reheater_in = 3.0e6  # Pa (3 MPa)
        self.T_reheater_out = 500.0 + 273.15  # K (500°C)
        self.P_extraction = 1.6e6  # Pa (1.6 MPa)
        self.P_condenser = 10.0e3  # Pa (10 kPa)
        
        # Isentropic efficiencies
        self.eta_HP = 0.85  # High-pressure turbine
        self.eta_MP = 0.80  # Medium-pressure turbine
        self.eta_LP = 0.85  # Low-pressure turbine
        
        # Pump efficiencies (assuming typical values)
        self.eta_pump = 0.75
        
        # Flow distribution parameters
        self.OFWH_fraction = 0.20  # Fraction of extracted steam to OFWH
        
        # Demand parameters
        self.max_power_demand = 84.0  # MW
        self.normal_heat_demand = 120.0  # MW
        self.cold_day_heat_demand = 200.0  # MW
        
        # Initial mass flow rate (to be optimized)
        self.m_dot_main = 100.0  # kg/s (initial guess)
        
        # Store state properties
        self.states = {}
        
        # Create empty results dictionary
        self.results = {}
        
    def calculate_state_properties(self):
        """Calculate thermodynamic properties at each state point"""
        states = {}
        
        # State 1: Boiler outlet
        states[1] = {
            'P': self.P_boiler,
            'T': self.T_boiler,
            'h': PropsSI('H', 'P', self.P_boiler, 'T', self.T_boiler, 'Water'),
            's': PropsSI('S', 'P', self.P_boiler, 'T', self.T_boiler, 'Water')
        }
        
        # State 2: Same as State 1 (Inlet to HP turbine)
        states[2] = states[1].copy()
        
        # State 3: HP turbine outlet / Reheater inlet
        h3_isentropic = PropsSI('H', 'P', self.P_reheater_in, 'S', states[1]['s'], 'Water')
        h3_actual = states[1]['h'] - self.eta_HP * (states[1]['h'] - h3_isentropic)
        states[3] = {
            'P': self.P_reheater_in,
            'h': h3_actual,
            'T': PropsSI('T', 'P', self.P_reheater_in, 'H', h3_actual, 'Water'),
            's': PropsSI('S', 'P', self.P_reheater_in, 'H', h3_actual, 'Water')
        }
        
        # State 4: Reheater outlet / MP turbine inlet
        states[4] = {
            'P': self.P_reheater_in,
            'T': self.T_reheater_out,
            'h': PropsSI('H', 'P', self.P_reheater_in, 'T', self.T_reheater_out, 'Water'),
            's': PropsSI('S', 'P', self.P_reheater_in, 'T', self.T_reheater_out, 'Water')
        }
        
        # State 5: MP turbine outlet / Extraction point
        h5_isentropic = PropsSI('H', 'P', self.P_extraction, 'S', states[4]['s'], 'Water')
        h5_actual = states[4]['h'] - self.eta_MP * (states[4]['h'] - h5_isentropic)
        states[5] = {
            'P': self.P_extraction,
            'h': h5_actual,
            'T': PropsSI('T', 'P', self.P_extraction, 'H', h5_actual, 'Water'),
            's': PropsSI('S', 'P', self.P_extraction, 'H', h5_actual, 'Water')
        }
        
        # State 6: LP turbine inlet (same as State 5)
        states[6] = states[5].copy()
        
        # State 7: LP turbine outlet / Condenser inlet
        h7_isentropic = PropsSI('H', 'P', self.P_condenser, 'S', states[6]['s'], 'Water')
        h7_actual = states[6]['h'] - self.eta_LP * (states[6]['h'] - h7_isentropic)
        states[7] = {
            'P': self.P_condenser,
            'h': h7_actual,
            'T': PropsSI('T', 'P', self.P_condenser, 'H', h7_actual, 'Water'),
            's': PropsSI('S', 'P', self.P_condenser, 'H', h7_actual, 'Water')
        }
        
        # State 8: Condenser outlet / Pump 1 inlet
        h8 = PropsSI('H', 'P', self.P_condenser, 'Q', 0, 'Water')  # Saturated liquid
        states[8] = {
            'P': self.P_condenser,
            'h': h8,
            'T': PropsSI('T', 'P', self.P_condenser, 'Q', 0, 'Water'),
            's': PropsSI('S', 'P', self.P_condenser, 'Q', 0, 'Water')
        }
        
        # State 9: Pump 1 outlet / OFWH inlet
        v8 = 1.0 / PropsSI('D', 'P', self.P_condenser, 'Q', 0, 'Water')  # Specific volume
        w_pump1 = v8 * (self.P_extraction - self.P_condenser) / self.eta_pump
        h9 = h8 + w_pump1
        states[9] = {
            'P': self.P_extraction,
            'h': h9,
            'T': PropsSI('T', 'P', self.P_extraction, 'H', h9, 'Water'),
            's': PropsSI('S', 'P', self.P_extraction, 'H', h9, 'Water')
        }
        
        # State 10: OFWH outlet / Pump 3 inlet (saturated liquid at extraction pressure)
        h10 = PropsSI('H', 'P', self.P_extraction, 'Q', 0, 'Water')
        states[10] = {
            'P': self.P_extraction,
            'h': h10,
            'T': PropsSI('T', 'P', self.P_extraction, 'Q', 0, 'Water'),
            's': PropsSI('S', 'P', self.P_extraction, 'Q', 0, 'Water')
        }
        
        # State 11: Pump 3 outlet
        v10 = 1.0 / PropsSI('D', 'P', self.P_extraction, 'Q', 0, 'Water')
        w_pump3 = v10 * (self.P_boiler - self.P_extraction) / self.eta_pump
        h11 = h10 + w_pump3
        states[11] = {
            'P': self.P_boiler,
            'h': h11,
            'T': PropsSI('T', 'P', self.P_boiler, 'H', h11, 'Water'),
            's': PropsSI('S', 'P', self.P_boiler, 'H', h11, 'Water')
        }
        
        # State 12: Expansion valve inlet (same as State 1)
        states[12] = states[1].copy()
        
        # State 13: Expansion valve outlet (isenthalpic expansion)
        states[13] = {
            'P': self.P_extraction,
            'h': states[12]['h'],  # Enthalpies equal across valve
            'T': PropsSI('T', 'P', self.P_extraction, 'H', states[12]['h'], 'Water'),
            's': PropsSI('S', 'P', self.P_extraction, 'H', states[12]['h'], 'Water')
        }
        
        # States 14 & 15: Extraction splits (same as State 5)
        states[14] = states[5].copy()  # To heating system
        states[15] = states[5].copy()  # To OFWH
        
        # State 16: Heating system outlet (assuming condensed to saturated liquid)
        states[16] = {
            'P': self.P_extraction,  # Assuming minimal pressure drop
            'h': PropsSI('H', 'P', self.P_extraction, 'Q', 0, 'Water'),
            'T': PropsSI('T', 'P', self.P_extraction, 'Q', 0, 'Water'),
            's': PropsSI('S', 'P', self.P_extraction, 'Q', 0, 'Water')
        }
        
        # State 17: Pump 2 outlet
        v16 = 1.0 / PropsSI('D', 'P', self.P_extraction, 'Q', 0, 'Water')
        w_pump2 = v16 * (self.P_boiler - self.P_extraction) / self.eta_pump
        h17 = states[16]['h'] + w_pump2
        states[17] = {
            'P': self.P_boiler,
            'h': h17,
            'T': PropsSI('T', 'P', self.P_boiler, 'H', h17, 'Water'),
            's': PropsSI('S', 'P', self.P_boiler, 'H', h17, 'Water')
        }
        
        # Store the states
        self.states = states
        
        return states
    def verify_ofwh_energy_balance(self, m_dot_main, extraction_fraction):
        """
        Verify the OFWH energy balance and check if outlet is liquid
        This method should be called after flow rates are determined
        """
        states = self.states
        
        # Calculate flow rates
        m_dot_extraction = extraction_fraction * m_dot_main
        m_dot_to_OFWH = m_dot_extraction * self.OFWH_fraction
        
        # Flow rate from condenser (state 9)
        m_dot_feedwater = m_dot_main - m_dot_extraction
        
        # Energy balance for OFWH:
        # m_dot_to_OFWH * h15 + m_dot_feedwater * h9 = (m_dot_to_OFWH + m_dot_feedwater) * h10
        
        # Calculate the actual enthalpy at state 10 based on energy balance
        h10_calculated = (m_dot_to_OFWH * states[15]['h'] + m_dot_feedwater * states[9]['h']) / (m_dot_to_OFWH + m_dot_feedwater)
        
        # Current assumption in the model
        h10_assumed = states[10]['h']
        
        # Calculate temperature based on calculated enthalpy
        T10_calculated = PropsSI('T', 'P', self.P_extraction, 'H', h10_calculated, 'Water')
        
        # Get saturation properties at the extraction pressure
        T_sat = PropsSI('T', 'P', self.P_extraction, 'Q', 0, 'Water')
        h_sat_liquid = PropsSI('H', 'P', self.P_extraction, 'Q', 0, 'Water')
        h_sat_vapor = PropsSI('H', 'P', self.P_extraction, 'Q', 1, 'Water')
        
        # Check if the calculated enthalpy is in the liquid region
        is_liquid = h10_calculated <= h_sat_liquid
        is_two_phase = h10_calculated > h_sat_liquid and h10_calculated < h_sat_vapor
        is_vapor = h10_calculated >= h_sat_vapor
        
        # Calculate quality if in two-phase region
        quality = 0
        if is_two_phase:
            quality = (h10_calculated - h_sat_liquid) / (h_sat_vapor - h_sat_liquid)
        
        # Output the results - using ASCII characters only
        print("\n=== OFWH Energy Balance Verification ===")
        print("Flow Rates:")
        print(f"  Main steam flow: {m_dot_main:.2f} kg/s")
        print(f"  Extraction to OFWH: {m_dot_to_OFWH:.2f} kg/s ({self.OFWH_fraction*100:.0f}% of extraction)")
        print(f"  Feedwater from condenser: {m_dot_feedwater:.2f} kg/s")
        
        print("\nEnthalpies:")
        print(f"  Extraction steam (h15): {states[15]['h']/1000:.2f} kJ/kg")
        print(f"  Feedwater from condenser (h9): {states[9]['h']/1000:.2f} kJ/kg")
        print(f"  Assumed OFWH outlet (h10): {h10_assumed/1000:.2f} kJ/kg")
        print(f"  Calculated OFWH outlet (h10): {h10_calculated/1000:.2f} kJ/kg")
        print(f"  Difference: {(h10_calculated - h10_assumed)/1000:.2f} kJ/kg")
        
        print("\nTemperatures:")
        print(f"  Assumed outlet temperature: {states[10]['T']-273.15:.2f} °C")
        print(f"  Calculated outlet temperature: {T10_calculated-273.15:.2f} °C")
        print(f"  Saturation temperature: {T_sat-273.15:.2f} °C")
        
        print("\nState Verification:")
        if is_liquid:
            print("  OFWH outlet is subcooled liquid [OK]")
            print(f"  Subcooling: {T_sat-T10_calculated:.2f} K")
        elif is_two_phase:
            print("  WARNING: OFWH outlet is two-phase mixture! [X]")
            print(f"  Calculated quality: {quality:.4f}")
        elif is_vapor:
            print("  WARNING: OFWH outlet is superheated vapor! [X]")
            print(f"  Superheat: {T10_calculated-T_sat:.2f} K")
        
        print("\nImplications:")
        if not is_liquid:
            print("  - The pump after OFWH requires liquid to operate properly")
            print("  - The model may need adjustment:")
            print("    1. Increase the fraction of extraction steam to OFWH")
            print("    2. Add subcooling in the OFWH")
            print("    3. Update the model to account for actual OFWH outlet state")
        else:
            print("  - The OFWH outlet is liquid, which is appropriate for the pump inlet")
            print("  - Current model assumption is reasonable, but the calculated value")
            print("    should be used for more accurate results")
        
        # Return the calculated values for potential use in the model
        return {
            'h10_calculated': h10_calculated,
            'T10_calculated': T10_calculated,
            'is_liquid': is_liquid,
            'quality': quality if is_two_phase else 0
        }
    def calculate_normal_operation(self):
        """Calculate system parameters for normal operation (84 MW power, 120 MW heat)"""
        states = self.states
        
        # Work output per kg of steam through each turbine section
        # CoolProp returns J/kg, convert to kJ/kg for clarity
        w_HP = (states[2]['h'] - states[3]['h']) / 1000  # kJ/kg
        w_MP = (states[4]['h'] - states[5]['h']) / 1000  # kJ/kg
        w_LP = (states[6]['h'] - states[7]['h']) / 1000  # kJ/kg
        
        # Heat available per kg for district heating
        q_heating = (states[14]['h'] - states[16]['h']) / 1000  # kJ/kg
        
        # Heat available from expansion valve bypass
        q_bypass = (states[13]['h'] - states[16]['h']) / 1000  # kJ/kg
        
        # First, determine optimal main steam flow rate to meet power demand
        # Assuming no bypass initially
        # Let y = fraction of main flow extracted for heating (including OFWH)
        
        # Try to solve for y and m_dot_main with no bypass
        # Extraction fraction without bypass
        y = 0.5  # Initial guess
        
        # Use iterative approach to find optimal flow rates
        for _ in range(10):  # Usually converges within a few iterations
            # Calculate m_dot_main based on power demand and current y
            # Power (MW) = flow (kg/s) * specific work (kJ/kg) / 1000
            # Therefore: flow = Power * 1000 / specific work
            m_dot_main = self.max_power_demand * 1000 / (w_HP + w_MP + (1-y)*w_LP)
            
            # Calculate extraction flow for heating
            m_dot_heating = y * m_dot_main * (1 - self.OFWH_fraction)
            
            # Calculate heat output (MW)
            heat_output = m_dot_heating * q_heating / 1000
            
            # Check if heat output meets demand
            if abs(heat_output - self.normal_heat_demand) < 0.1:
                break
            
            # Adjust y based on heat output
            if heat_output < self.normal_heat_demand:
                y += 0.01
            else:
                y -= 0.01
                
            # Ensure y stays within bounds the maximum 6 can occure is 0.6
            y = max(0.01, min(0.6, y))

        
        # Check if we need bypass flow
        bypass_needed = heat_output < self.normal_heat_demand
        m_dot_bypass = 0
        
        if bypass_needed:
            # Calculate required bypass flow
            additional_heat_needed = self.normal_heat_demand - heat_output
            m_dot_bypass = additional_heat_needed * 1000 / q_bypass
        
        # Final flow rates
        self.m_dot_main = m_dot_main
        m_dot_extraction = y * m_dot_main
        m_dot_heating = m_dot_extraction * (1 - self.OFWH_fraction)
        m_dot_OFWH = m_dot_extraction * self.OFWH_fraction
        m_dot_LP = m_dot_main - m_dot_extraction
        
        # Calculate power output from each turbine section (MW)
        power_HP = m_dot_main * w_HP / 1000
        power_MP = m_dot_main * w_MP / 1000
        power_LP = m_dot_LP * w_LP / 1000
        total_power = power_HP + power_MP + power_LP
        
        # Calculate actual heat output (MW)
        actual_heat_output = m_dot_heating * q_heating / 1000 + m_dot_bypass * q_bypass / 1000
        
        # Verify OFWH energy balance before calculating heat input
        ofwh_results = self.verify_ofwh_energy_balance(self.m_dot_main, y)
        
        # Update OFWH state if it's liquid
        model_updated = False
        if ofwh_results['is_liquid']:
            model_updated = self.update_ofwh_state(ofwh_results)
        
        # If model was updated, recalculate affected parameters
        if model_updated:
            # Recalculate boiler heat input with updated state 11
            h_feedwater = ((m_dot_heating + m_dot_bypass) * states[17]['h'] + 
                        (m_dot_main - m_dot_heating - m_dot_bypass) * states[11]['h']) / m_dot_main
        else:
            # Use original states
            h_feedwater = ((m_dot_heating + m_dot_bypass) * states[17]['h'] + 
                        (m_dot_main - m_dot_heating - m_dot_bypass) * states[11]['h']) / m_dot_main
        
        # Calculate heat input in boiler
        q_boiler = (states[1]['h'] - h_feedwater) / 1000 * m_dot_main / 1000  # MW
        
        # Calculate heat input in reheater
        q_reheater = (states[4]['h'] - states[3]['h']) / 1000 * m_dot_main / 1000  # MW
        
        # Total heat input
        total_heat_input = q_boiler + q_reheater
        
        # Calculate cogeneration efficiency
        eta_cogen = (total_power + actual_heat_output) / total_heat_input
        
        # Calculate heat to power ratio
        heat_to_power_ratio = actual_heat_output / total_power
        
        # Store results
        results = {
            'Main Steam Flow (kg/s)': m_dot_main,
            'Extraction Fraction': y,
            'Bypass Flow (kg/s)': m_dot_bypass,
            'HP Turbine Power (MW)': power_HP,
            'MP Turbine Power (MW)': power_MP,
            'LP Turbine Power (MW)': power_LP,
            'Total Power Output (MW)': total_power,
            'Heat Output (MW)': actual_heat_output,
            'Boiler Heat Input (MW)': q_boiler,
            'Reheater Heat Input (MW)': q_reheater,
            'Total Heat Input (MW)': total_heat_input,
            'Cogeneration Efficiency': eta_cogen,
            'Heat to Power Ratio': heat_to_power_ratio,
            'OFWH Outlet State': 'Liquid' if ofwh_results['is_liquid'] else 'Non-liquid',
            'OFWH Outlet Quality': ofwh_results['quality'] if 'quality' in ofwh_results else 0
        }
        
        self.results['normal'] = results
        return results

# Similar updates to calculate_cold_day_operation() would be needed        
    def calculate_cold_day_operation(self):
        """Calculate system parameters for cold day operation (200 MW heat)"""
        states = self.states
        
        # Work output per kg of steam through each turbine section
        # CoolProp returns J/kg, convert to kJ/kg
        w_HP = (states[2]['h'] - states[3]['h']) / 1000  # kJ/kg
        w_MP = (states[4]['h'] - states[5]['h']) / 1000  # kJ/kg
        w_LP = (states[6]['h'] - states[7]['h']) / 1000  # kJ/kg
        
        # Heat available per kg for district heating
        q_heating = (states[14]['h'] - states[16]['h']) / 1000  # kJ/kg
        
        # Heat available from expansion valve bypass
        q_bypass = (states[13]['h'] - states[16]['h']) / 1000  # kJ/kg
        
        # For cold day, priority is heating demand
        # Use the same main flow rate as normal operation
        m_dot_main = self.m_dot_main
        
        # First try to meet heating demand with maximum extraction
        # Maximum extraction fraction (keeping some flow for LP turbine)
        y_max = 0.6  # Allow up to 95% extraction
        
        # Calculate maximum heat from extraction
        m_dot_extraction_max = y_max * m_dot_main
        m_dot_heating_max = m_dot_extraction_max * (1 - self.OFWH_fraction)
        max_heat_from_extraction = m_dot_heating_max * q_heating / 1000
        
        # Check if we need bypass flow
        bypass_needed = max_heat_from_extraction < self.cold_day_heat_demand
        
        if bypass_needed:
            # Set extraction to maximum
            y = y_max
            m_dot_extraction = y * m_dot_main
            m_dot_heating = m_dot_extraction * (1 - self.OFWH_fraction)
            
            # Calculate required bypass flow
            additional_heat_needed = self.cold_day_heat_demand - (m_dot_heating * q_heating / 1000)
            m_dot_bypass = additional_heat_needed * 1000 / q_bypass
            
            # Check if bypass flow is feasible
            if m_dot_bypass > m_dot_main * 0.5:  # Arbitrarily limiting bypass to 50% of main flow
                print("WARNING: Required bypass flow may be too high for practical operation.")
                print(f"Bypass flow: {m_dot_bypass:.2f} kg/s ({m_dot_bypass/m_dot_main*100:.1f}% of main flow)")
        else:
            # Calculate the exact extraction needed
            heat_needed = self.cold_day_heat_demand
            m_dot_heating_needed = heat_needed * 1000 / q_heating
            m_dot_extraction_needed = m_dot_heating_needed / (1 - self.OFWH_fraction)
            y = m_dot_extraction_needed / m_dot_main
            m_dot_bypass = 0
        
        # Final flow rates
        m_dot_extraction = y * m_dot_main
        m_dot_heating = m_dot_extraction * (1 - self.OFWH_fraction)
        m_dot_OFWH = m_dot_extraction * self.OFWH_fraction
        m_dot_LP = m_dot_main - m_dot_extraction - m_dot_bypass
        
        # Calculate power output from each turbine section (MW)
        power_HP = m_dot_main * w_HP / 1000
        power_MP = m_dot_main * w_MP / 1000
        power_LP = m_dot_LP * w_LP / 1000
        total_power = power_HP + power_MP + power_LP
        
        # Calculate actual heat output (MW)
        actual_heat_output = m_dot_heating * q_heating / 1000
        if m_dot_bypass > 0:
            actual_heat_output += m_dot_bypass * q_bypass / 1000
        
        # Verify OFWH energy balance before calculating heat input
        ofwh_results = self.verify_ofwh_energy_balance(m_dot_main, y)
        
        # Update OFWH state if it's liquid
        model_updated = False
        if ofwh_results['is_liquid']:
            model_updated = self.update_ofwh_state(ofwh_results)
        
        # Calculate heat input in boiler
        if model_updated:
            # Use updated state 11
            h_feedwater = ((m_dot_heating + m_dot_bypass) * states[17]['h'] + 
                        (m_dot_main - m_dot_heating - m_dot_bypass) * states[11]['h']) / m_dot_main
        else:
            # Use original states
            h_feedwater = ((m_dot_heating + m_dot_bypass) * states[17]['h'] + 
                        (m_dot_main - m_dot_heating - m_dot_bypass) * states[11]['h']) / m_dot_main
        
        q_boiler = (states[1]['h'] - h_feedwater) / 1000 * m_dot_main / 1000  # MW
        
        # Calculate heat input in reheater
        q_reheater = (states[4]['h'] - states[3]['h']) / 1000 * m_dot_main / 1000  # MW
        
        # Total heat input
        total_heat_input = q_boiler + q_reheater
        
        # Calculate cogeneration efficiency
        eta_cogen = (total_power + actual_heat_output) / total_heat_input
        
        # Calculate heat to power ratio
        heat_to_power_ratio = actual_heat_output / total_power
        
        # Store results
        results = {
            'Main Steam Flow (kg/s)': m_dot_main,
            'Extraction Fraction': y,
            'Bypass Flow (kg/s)': m_dot_bypass,
            'HP Turbine Power (MW)': power_HP,
            'MP Turbine Power (MW)': power_MP,
            'LP Turbine Power (MW)': power_LP,
            'Total Power Output (MW)': total_power,
            'Heat Output (MW)': actual_heat_output,
            'Boiler Heat Input (MW)': q_boiler,
            'Reheater Heat Input (MW)': q_reheater,
            'Total Heat Input (MW)': total_heat_input,
            'Cogeneration Efficiency': eta_cogen,
            'Heat to Power Ratio': heat_to_power_ratio,
            'OFWH Outlet State': 'Liquid' if ofwh_results['is_liquid'] else 'Non-liquid',
            'OFWH Outlet Quality': ofwh_results['quality'] if 'quality' in ofwh_results else 0
        }
        
        # Print warnings if OFWH state is not liquid in cold day operation
        if not ofwh_results['is_liquid']:
            print("\nWARNING: Cold day operation with high extraction rates may cause")
            print("OFWH outlet to be in two-phase or vapor state, which is not suitable")
            print("for pump operation. Consider increasing OFWH fraction for cold day.")
        
        self.results['cold_day'] = results
        return results    
    def generate_daily_demand_profile(self):
        """Generate 24-hour demand profiles for electricity and heat"""
        hours = np.arange(0, 24)
        
        # Electricity demand pattern (percentage of peak)
        # Morning peak, afternoon plateau, evening peak
        elec_pattern = np.array([
            0.5, 0.4, 0.3, 0.4, 0.6, 0.8,     # 0-5 (night/early morning)
            0.9, 1.0, 0.9, 0.8, 0.75, 0.8,    # 6-11 (morning/noon)
            0.85, 0.9, 0.85, 0.8, 0.85, 0.9,  # 12-17 (afternoon)
            0.95, 1.0, 0.9, 0.8, 0.7, 0.6     # 18-23 (evening/night)
        ])
        
        # Heating demand pattern (percentage of peak)
        # Higher in early morning and evening, lower during day
        heat_pattern = np.array([
            0.8, 0.75, 0.7, 0.7, 0.75, 0.9,   # 0-5 (night/early morning)
            1.0, 0.9, 0.8, 0.7, 0.6, 0.5,     # 6-11 (morning/noon)
            0.5, 0.5, 0.6, 0.7, 0.8, 0.9,     # 12-17 (afternoon)
            1.0, 0.95, 0.9, 0.85, 0.8, 0.8    # 18-23 (evening/night)
        ])
        
        # Calculate actual demand values
        elec_demand = elec_pattern * self.max_power_demand
        heat_demand = heat_pattern * self.normal_heat_demand
        
        # Create dataframe
        demand_df = pd.DataFrame({
            'Hour': hours,
            'Electricity Demand (MW)': elec_demand,
            'Heat Demand (MW)': heat_demand
        })
        
        return demand_df
    
    def plot_daily_demand(self, demand_df):
        """Plot the daily demand profiles"""
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.plot(demand_df['Hour'], demand_df['Electricity Demand (MW)'], 'b-o')
        plt.title('Daily Electricity Demand Profile')
        plt.xlabel('Hour of Day')
        plt.ylabel('Demand (MW)')
        plt.grid(True)
        plt.xticks(range(0, 24, 2))
        
        plt.subplot(1, 2, 2)
        plt.plot(demand_df['Hour'], demand_df['Heat Demand (MW)'], 'r-o')
        plt.title('Daily Heat Demand Profile')
        plt.xlabel('Hour of Day')
        plt.ylabel('Demand (MW)')
        plt.grid(True)
        plt.xticks(range(0, 24, 2))
        
        plt.tight_layout()
        plt.show()
    
    def run_analysis(self):
        """Run the complete CHP system analysis"""
        # Calculate state properties
        self.calculate_state_properties()
        
        # Calculate normal operation parameters
        normal_results = self.calculate_normal_operation()
        
        # Calculate cold day operation parameters
        cold_day_results = self.calculate_cold_day_operation()
        
        return {
            'normal': normal_results,
            'cold_day': cold_day_results
        }
    
    def print_results(self, case='all'):
        """Print the results in a formatted manner"""
        if case == 'all' or case == 'normal':
            print("\n=== Normal Operation Results ===")
            for key, value in self.results['normal'].items():
                if isinstance(value, str):
                    # Handle string values (like 'OFWH Outlet State')
                    print(f"{key}: {value}")
                elif 'Efficiency' in key:
                    # Format efficiencies as percentages
                    print(f"{key}: {value:.4f} ({value*100:.2f}%)")
                else:
                    # Format other numerical values with 2 decimal places
                    print(f"{key}: {value:.2f}")
        
        if case == 'all' or case == 'cold_day':
            print("\n=== Cold Day Operation Results ===")
            for key, value in self.results['cold_day'].items():
                if isinstance(value, str):
                    # Handle string values
                    print(f"{key}: {value}")
                elif 'Efficiency' in key:
                    # Format efficiencies as percentages
                    print(f"{key}: {value:.4f} ({value*100:.2f}%)")
                else:
                    # Format other numerical values with 2 decimal places
                    print(f"{key}: {value:.2f}")
    def print_state_properties(self):
        """Print the properties at each state point"""
        print("\n=== State Point Properties ===")
        for state, props in self.states.items():
            print(f"State {state}:")
            print(f"  Pressure: {props['P']/1e6:.4f} MPa")
            print(f"  Temperature: {props['T']-273.15:.2f} °C")
            print(f"  Enthalpy: {props['h']/1000:.2f} kJ/kg")
            print(f"  Entropy: {props['s']/1000:.4f} kJ/kg·K")
            print()
    # 2. NOW ADD THESE METHODS TO YOUR CLASS

    def calculate_hourly_performance(self):
        """Calculate hourly performance including surplus/deficit of power and heat"""
        # Generate demand profile if not already done
        demand_df = self.generate_daily_demand_profile()
        
        # Get our system's design parameters
        normal_results = self.results['normal']
        m_dot_main = normal_results['Main Steam Flow (kg/s)']
        
        # Extract state properties for calculations
        states = self.states
        
        # Work output per kg of steam through each turbine section
        w_HP = (states[2]['h'] - states[3]['h']) / 1000  # kJ/kg
        w_MP = (states[4]['h'] - states[5]['h']) / 1000  # kJ/kg
        w_LP = (states[6]['h'] - states[7]['h']) / 1000  # kJ/kg
        
        # Heat available per kg for district heating
        q_heating = (states[14]['h'] - states[16]['h']) / 1000  # kJ/kg
        
        # Heat available from expansion valve bypass
        q_bypass = (states[13]['h'] - states[16]['h']) / 1000  # kJ/kg
        
        # Storage for hourly results
        hourly_results = []
        
        # For each hour
        for _, row in demand_df.iterrows():
            hour = row['Hour']
            power_demand = row['Electricity Demand (MW)']
            heat_demand = row['Heat Demand (MW)']
            
            # Calculate optimal operating point for this hour's demands
            # Initial guess for extraction fraction
            y = 0.5
            
            # Use iterative approach to find optimal extraction fraction
            for _ in range(10):
                # Calculate required main steam flow for power demand
                m_dot_required = power_demand * 1000 / (w_HP/1000 + w_MP/1000 + (1-y)*w_LP/1000)
                
                # Check if this flow is within our system capacity
                if m_dot_required > m_dot_main:
                    # Can't meet power demand with this extraction
                    # Will calculate actual output after breaking loop
                    break
                
                # Calculate heating with this extraction
                m_dot_heating = y * m_dot_required * (1 - self.OFWH_fraction)
                heat_output = m_dot_heating * q_heating / 1000
                
                # Check if heat output meets demand
                if abs(heat_output - heat_demand) < 0.1:
                    # We've found a good operating point
                    break
                
                # Adjust extraction fraction based on heat output
                if heat_output < heat_demand:
                    y += 0.05  # Increase extraction
                else:
                    y -= 0.05  # Decrease extraction
                
                # Ensure extraction fraction stays within bounds
                y = max(0.05, min(0.95, y))
            
            # Now we have an approximate operating point, finalize calculations
            
            # Case 1: We can meet both demands with just the right extraction
            if m_dot_required <= m_dot_main and abs(heat_output - heat_demand) < 0.5:
                m_dot_actual = m_dot_required
                y_actual = y
                m_dot_extraction = y_actual * m_dot_actual
                m_dot_heating = m_dot_extraction * (1 - self.OFWH_fraction)
                m_dot_OFWH = m_dot_extraction * self.OFWH_fraction
                m_dot_LP = m_dot_actual - m_dot_extraction
                m_dot_bypass = 0
                
                # Calculate actual outputs
                power_actual = power_demand  # We're meeting exact demand
                heat_actual = m_dot_heating * q_heating / 1000
                
            # Case 2: We need bypass flow to meet heat demand
            elif m_dot_required <= m_dot_main and heat_output < heat_demand:
                m_dot_actual = m_dot_required
                y_actual = y
                m_dot_extraction = y_actual * m_dot_actual
                m_dot_heating = m_dot_extraction * (1 - self.OFWH_fraction)
                
                # Calculate required bypass
                heat_from_extraction = m_dot_heating * q_heating / 1000
                additional_heat_needed = heat_demand - heat_from_extraction
                m_dot_bypass = additional_heat_needed * 1000 / q_bypass
                
                # Check if bypass flow is reasonable
                if m_dot_bypass > m_dot_actual * 0.5:  # Limit bypass to 50% of main flow
                    m_dot_bypass = m_dot_actual * 0.5
                    
                m_dot_LP = m_dot_actual - m_dot_extraction - m_dot_bypass
                
                # Calculate actual outputs
                power_actual = m_dot_actual * (w_HP + w_MP) / 1000 + m_dot_LP * w_LP / 1000
                heat_actual = heat_from_extraction + m_dot_bypass * q_bypass / 1000
                
            # Case 3: We're limited by main flow capacity
            else:
                # Use maximum flow and prioritize heating (as specified)
                m_dot_actual = m_dot_main
                
                # Calculate required extraction for heat
                m_dot_heating_required = heat_demand * 1000 / q_heating
                extraction_required = m_dot_heating_required / ((1 - self.OFWH_fraction) * m_dot_actual)
                
                # Cap extraction at 95%
                if extraction_required > 0.95:
                    # Need bypass flow as well
                    y_actual = 0.95
                    m_dot_extraction = y_actual * m_dot_actual
                    m_dot_heating = m_dot_extraction * (1 - self.OFWH_fraction)
                    
                    heat_from_extraction = m_dot_heating * q_heating / 1000
                    additional_heat_needed = heat_demand - heat_from_extraction
                    
                    if additional_heat_needed > 0:
                        m_dot_bypass = additional_heat_needed * 1000 / q_bypass
                        if m_dot_bypass > m_dot_actual * 0.5:  # Limit bypass
                            m_dot_bypass = m_dot_actual * 0.5
                    else:
                        m_dot_bypass = 0
                else:
                    # Can meet heat demand with extraction alone
                    y_actual = extraction_required
                    m_dot_extraction = y_actual * m_dot_actual
                    m_dot_heating = m_dot_extraction * (1 - self.OFWH_fraction)
                    m_dot_bypass = 0
                
                m_dot_LP = m_dot_actual - m_dot_extraction - m_dot_bypass
                
                # Calculate actual outputs
                power_actual = m_dot_actual * (w_HP + w_MP) / 1000 + m_dot_LP * w_LP / 1000
                heat_actual = m_dot_heating * q_heating / 1000
                if m_dot_bypass > 0:
                    heat_actual += m_dot_bypass * q_bypass / 1000
            
            # Calculate surplus/deficit
            power_surplus = power_actual - power_demand
            heat_surplus = heat_actual - heat_demand
            
            # Store hourly results
            hour_result = {
                'Hour': hour,
                'Power Demand (MW)': power_demand,
                'Heat Demand (MW)': heat_demand,
                'Power Output (MW)': power_actual,
                'Heat Output (MW)': heat_actual,
                'Power Surplus (MW)': power_surplus,
                'Heat Surplus (MW)': heat_surplus,
                'Main Flow (kg/s)': m_dot_actual,
                'Extraction Fraction': y_actual,
                'Bypass Flow (kg/s)': m_dot_bypass
            }
            
            hourly_results.append(hour_result)
        
        # Convert to DataFrame
        hourly_df = pd.DataFrame(hourly_results)
        return hourly_df

    def plot_daily_demand(self, demand_df):
        """Create an enhanced stackplot visualization of daily demand profiles"""
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.stackplot(demand_df['Hour'], demand_df['Electricity Demand (MW)'],
                    colors=['#1f77b4'], alpha=0.7)
        plt.plot(demand_df['Hour'], demand_df['Electricity Demand (MW)'], 'b-', linewidth=2)
        plt.title('Daily Electricity Demand Profile')
        plt.xlabel('Hour of Day')
        plt.ylabel('Demand (MW)')
        plt.grid(True)
        plt.xticks(range(0, 24, 2))
        
        plt.subplot(1, 2, 2)
        plt.stackplot(demand_df['Hour'], demand_df['Heat Demand (MW)'],
                    colors=['#ff7f0e'], alpha=0.7)
        plt.plot(demand_df['Hour'], demand_df['Heat Demand (MW)'], 'r-', linewidth=2)
        plt.title('Daily Heat Demand Profile')
        plt.xlabel('Hour of Day')
        plt.ylabel('Demand (MW)')
        plt.grid(True)
        plt.xticks(range(0, 24, 2))
        
        plt.tight_layout()
        plt.show()
#
    def plot_hourly_surplus(self, hourly_df):
        """Plot hourly performance including surplus/deficit"""
        plt.figure(figsize=(15, 10))
        
        # Power plot
        plt.subplot(2, 1, 1)
        plt.plot(hourly_df['Hour'], hourly_df['Power Demand (MW)'], 'b-o', label='Demand')
        plt.plot(hourly_df['Hour'], hourly_df['Power Output (MW)'], 'r-s', label='Output')
        plt.fill_between(hourly_df['Hour'], 
                        hourly_df['Power Demand (MW)'], 
                        hourly_df['Power Output (MW)'],
                        where=(hourly_df['Power Output (MW)'] > hourly_df['Power Demand (MW)']),
                        color='green', alpha=0.3, label='Surplus')
        plt.fill_between(hourly_df['Hour'], 
                        hourly_df['Power Demand (MW)'], 
                        hourly_df['Power Output (MW)'],
                        where=(hourly_df['Power Output (MW)'] < hourly_df['Power Demand (MW)']),
                        color='red', alpha=0.3, label='Deficit')
        plt.title('Hourly Electricity Performance')
        plt.xlabel('Hour of Day')
        plt.ylabel('Power (MW)')
        plt.grid(True)
        plt.legend()
        plt.xticks(range(0, 24, 2))
        
        # Heat plot
        plt.subplot(2, 1, 2)
        plt.plot(hourly_df['Hour'], hourly_df['Heat Demand (MW)'], 'b-o', label='Demand')
        plt.plot(hourly_df['Hour'], hourly_df['Heat Output (MW)'], 'r-s', label='Output')
        plt.fill_between(hourly_df['Hour'], 
                        hourly_df['Heat Demand (MW)'], 
                        hourly_df['Heat Output (MW)'],
                        where=(hourly_df['Heat Output (MW)'] > hourly_df['Heat Demand (MW)']),
                        color='green', alpha=0.3, label='Surplus')
        plt.fill_between(hourly_df['Hour'], 
                        hourly_df['Heat Demand (MW)'], 
                        hourly_df['Heat Output (MW)'],
                        where=(hourly_df['Heat Output (MW)'] < hourly_df['Heat Demand (MW)']),
                        color='red', alpha=0.3, label='Deficit')
        plt.title('Hourly Heat Performance')
        plt.xlabel('Hour of Day')
        plt.ylabel('Heat (MW)')
        plt.grid(True)
        plt.legend()
        plt.xticks(range(0, 24, 2))
        
        plt.tight_layout()
        plt.show()
        
        # Additional plot for control parameters
        plt.figure(figsize=(12, 6))
        plt.plot(hourly_df['Hour'], hourly_df['Extraction Fraction'], 'b-o', label='Extraction Fraction')
        plt.plot(hourly_df['Hour'], hourly_df['Bypass Flow (kg/s)'] / hourly_df['Main Flow (kg/s)'], 
                'r-s', label='Bypass Fraction')
        plt.title('Hourly Control Parameters')
        plt.xlabel('Hour of Day')
        plt.ylabel('Fraction')
        plt.grid(True)
        plt.legend()
        plt.xticks(range(0, 24, 2))
        plt.tight_layout()
        plt.show()
        
        # Summary statistics
        total_power_generated = hourly_df['Power Output (MW)'].sum()
        total_power_demand = hourly_df['Power Demand (MW)'].sum()
        total_heat_generated = hourly_df['Heat Output (MW)'].sum()
        total_heat_demand = hourly_df['Heat Demand (MW)'].sum()
        
        print(f"Daily Power Generation: {total_power_generated:.2f} MWh")
        print(f"Daily Power Demand: {total_power_demand:.2f} MWh")
        print(f"Net Power Surplus: {total_power_generated - total_power_demand:.2f} MWh")
        print(f"Daily Heat Generation: {total_heat_generated:.2f} MWh")
        print(f"Daily Heat Demand: {total_heat_demand:.2f} MWh")
        print(f"Net Heat Surplus: {total_heat_generated - total_heat_demand:.2f} MWh") 
#    
    def plot_production_demand_surplus(self, hourly_df):
        """Create comprehensive visualizations of CHP production, demand, and surplus"""
        # Create figure with 2 subplots (electricity and heat)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 12))
        
        hours = hourly_df['Hour']
        
        # 1. ELECTRICITY PLOT
        # Base demand area
        ax1.fill_between(hours, 0, hourly_df['Power Demand (MW)'], 
                        color='lightblue', alpha=0.7, label='Demand')
        
        # Output line
        ax1.plot(hours, hourly_df['Power Output (MW)'], 
                color='blue', linewidth=2, label='CHP Output')
        
        # Surplus and deficit areas
        ax1.fill_between(hours, hourly_df['Power Demand (MW)'], 
                        hourly_df['Power Output (MW)'],
                        where=(hourly_df['Power Output (MW)'] > hourly_df['Power Demand (MW)']),
                        color='green', alpha=0.5, label='Surplus')
        
        ax1.fill_between(hours, hourly_df['Power Demand (MW)'], 
                        hourly_df['Power Output (MW)'],
                        where=(hourly_df['Power Output (MW)'] < hourly_df['Power Demand (MW)']),
                        color='red', alpha=0.5, label='Deficit')
        
        ax1.set_title('Electricity Production, Demand and Surplus')
        ax1.set_xlabel('Hour of Day')
        ax1.set_ylabel('Power (MW)')
        ax1.set_xlim(0, 23)
        ax1.set_xticks(range(0, 24, 2))
        ax1.legend()
        ax1.grid(True)
        
        # Add statistics
        total_power_surplus = hourly_df['Power Surplus (MW)'].copy()
        total_power_surplus[total_power_surplus < 0] = 0
        total_surplus = total_power_surplus.sum()
        ax1.text(0.02, 0.9, f'Total Surplus: {total_surplus:.1f} MWh', 
                transform=ax1.transAxes, fontsize=10,
                bbox=dict(facecolor='white', alpha=0.7))
        
        # 2. HEAT PLOT
        # Base demand area
        ax2.fill_between(hours, 0, hourly_df['Heat Demand (MW)'], 
                        color='mistyrose', alpha=0.7, label='Demand')
        
        # Output line
        ax2.plot(hours, hourly_df['Heat Output (MW)'], 
                color='red', linewidth=2, label='CHP Output')
        
        # Surplus and deficit areas
        ax2.fill_between(hours, hourly_df['Heat Demand (MW)'], 
                        hourly_df['Heat Output (MW)'],
                        where=(hourly_df['Heat Output (MW)'] > hourly_df['Heat Demand (MW)']),
                        color='green', alpha=0.5, label='Surplus')
        
        ax2.fill_between(hours, hourly_df['Heat Demand (MW)'], 
                        hourly_df['Heat Output (MW)'],
                        where=(hourly_df['Heat Output (MW)'] < hourly_df['Heat Demand (MW)']),
                        color='red', alpha=0.5, label='Deficit')
        
        ax2.set_title('Heat Production, Demand and Surplus')
        ax2.set_xlabel('Hour of Day')
        ax2.set_ylabel('Heat (MW)')
        ax2.set_xlim(0, 23)
        ax2.set_xticks(range(0, 24, 2))
        ax2.legend()
        ax2.grid(True)
        
        # Add statistics
        total_heat_surplus = hourly_df['Heat Surplus (MW)'].copy()
        total_heat_surplus[total_heat_surplus < 0] = 0
        total_surplus = total_heat_surplus.sum()
        ax2.text(0.02, 0.9, f'Total Surplus: {total_surplus:.1f} MWh', 
                transform=ax2.transAxes, fontsize=10,
                bbox=dict(facecolor='white', alpha=0.7))
        
        plt.tight_layout()
        plt.show()
        
        # Create additional plot with control parameters
        plt.figure(figsize=(12, 6))
        plt.plot(hours, hourly_df['Extraction Fraction'], 'b-o', label='Extraction Fraction')
        plt.plot(hours, hourly_df['Bypass Flow (kg/s)'] / hourly_df['Main Flow (kg/s)'], 
                'r-s', label='Bypass Fraction')
        plt.title('Hourly Control Parameters')
        plt.xlabel('Hour of Day')
        plt.ylabel('Fraction')
        plt.grid(True)
        plt.legend()
        plt.xticks(range(0, 24, 2))
        plt.tight_layout()
        plt.show()
        
        return fig

if __name__ == "__main__":
    # Create CHP system
    chp = CHPSystem()
    
    # Run analysis
    results = chp.run_analysis()
    
    # Print detailed state properties
    chp.print_state_properties()
    
    # Print results
    chp.print_results()
    
    # Generate demand profiles
    demand_df = chp.generate_daily_demand_profile()
    chp.plot_daily_demand(demand_df)
    
    # Calculate hourly performance
    hourly_df = chp.calculate_hourly_performance()
    
    # Plot results
    chp.plot_hourly_surplus(hourly_df)
    
    # Save data
    hourly_df.to_csv('chp_hourly_performance.csv', index=False)
    print("Hourly performance data saved to 'chp_hourly_performance.csv'")
    
    print("\nCHP system design completed successfully.")
    def calculate_hourly_performance(self):
        """Calculate hourly performance including surplus/deficit of power and heat"""
        # Generate demand profile if not already done
        demand_df = self.generate_daily_demand_profile()
        
        # Get our system's design parameters
        normal_results = self.results['normal']
        m_dot_main = normal_results['Main Steam Flow (kg/s)']
        
        # Extract state properties for calculations
        states = self.states
        
        # Work output per kg of steam through each turbine section
        w_HP = (states[2]['h'] - states[3]['h']) / 1000  # kJ/kg
        w_MP = (states[4]['h'] - states[5]['h']) / 1000  # kJ/kg
        w_LP = (states[6]['h'] - states[7]['h']) / 1000  # kJ/kg
        
        # Heat available per kg for district heating
        q_heating = (states[14]['h'] - states[16]['h']) / 1000  # kJ/kg
        
        # Heat available from expansion valve bypass
        q_bypass = (states[13]['h'] - states[16]['h']) / 1000  # kJ/kg
        
        # Storage for hourly results
        hourly_results = []
        
        # For each hour
        for _, row in demand_df.iterrows():
            hour = row['Hour']
            power_demand = row['Electricity Demand (MW)']
            heat_demand = row['Heat Demand (MW)']
            
            # Calculate optimal operating point for this hour's demands
            # Initial guess for extraction fraction
            y = 0.5
            
            # Use iterative approach to find optimal extraction fraction
            for _ in range(10):
                # Calculate required main steam flow for power demand
                m_dot_required = power_demand * 1000 / (w_HP + w_MP + (1-y)*w_LP)
                
                # Check if this flow is within our system capacity
                if m_dot_required > m_dot_main:
                    # Can't meet power demand with this extraction
                    # Will calculate actual output after breaking loop
                    break
                
                # Calculate heating with this extraction
                m_dot_heating = y * m_dot_required * (1 - self.OFWH_fraction)
                heat_output = m_dot_heating * q_heating / 1000
                
                # Check if heat output meets demand
                if abs(heat_output - heat_demand) < 0.1:
                    # We've found a good operating point
                    break
                
                # Adjust extraction fraction based on heat output
                if heat_output < heat_demand:
                    y += 0.05  # Increase extraction
                else:
                    y -= 0.05  # Decrease extraction
                
                # Ensure extraction fraction stays within bounds
                y = max(0.05, min(0.95, y))
            
            # Now we have an approximate operating point, finalize calculations
            
            # Case 1: We can meet both demands with just the right extraction
            if m_dot_required <= m_dot_main and abs(heat_output - heat_demand) < 0.5:
                m_dot_actual = m_dot_required
                y_actual = y
                m_dot_extraction = y_actual * m_dot_actual
                m_dot_heating = m_dot_extraction * (1 - self.OFWH_fraction)
                m_dot_OFWH = m_dot_extraction * self.OFWH_fraction
                m_dot_LP = m_dot_actual - m_dot_extraction
                m_dot_bypass = 0
                
                # Calculate actual outputs
                power_actual = power_demand  # We're meeting exact demand
                heat_actual = m_dot_heating * q_heating / 1000
                
            # Case 2: We need bypass flow to meet heat demand
            elif m_dot_required <= m_dot_main and heat_output < heat_demand:
                m_dot_actual = m_dot_required
                y_actual = y
                m_dot_extraction = y_actual * m_dot_actual
                m_dot_heating = m_dot_extraction * (1 - self.OFWH_fraction)
                
                # Calculate required bypass
                heat_from_extraction = m_dot_heating * q_heating / 1000
                additional_heat_needed = heat_demand - heat_from_extraction
                m_dot_bypass = additional_heat_needed * 1000 / q_bypass
                
                # Check if bypass flow is reasonable
                if m_dot_bypass > m_dot_actual * 0.5:  # Limit bypass to 50% of main flow
                    m_dot_bypass = m_dot_actual * 0.5
                    
                m_dot_LP = m_dot_actual - m_dot_extraction - m_dot_bypass
                
                # Calculate actual outputs
                power_actual = m_dot_actual * (w_HP + w_MP) / 1000 + m_dot_LP * w_LP / 1000
                heat_actual = heat_from_extraction + m_dot_bypass * q_bypass / 1000
                
            # Case 3: We're limited by main flow capacity
            else:
                # Use maximum flow and prioritize heating (as specified)
                m_dot_actual = m_dot_main
                
                # Calculate required extraction for heat
                m_dot_heating_required = heat_demand * 1000 / q_heating
                extraction_required = m_dot_heating_required / ((1 - self.OFWH_fraction) * m_dot_actual)
                
                # Cap extraction at 95%
                if extraction_required > 0.95:
                    # Need bypass flow as well
                    y_actual = 0.95
                    m_dot_extraction = y_actual * m_dot_actual
                    m_dot_heating = m_dot_extraction * (1 - self.OFWH_fraction)
                    
                    heat_from_extraction = m_dot_heating * q_heating / 1000
                    additional_heat_needed = heat_demand - heat_from_extraction
                    
                    if additional_heat_needed > 0:
                        m_dot_bypass = additional_heat_needed * 1000 / q_bypass
                        if m_dot_bypass > m_dot_actual * 0.5:  # Limit bypass
                            m_dot_bypass = m_dot_actual * 0.5
                    else:
                        m_dot_bypass = 0
                else:
                    # Can meet heat demand with extraction alone
                    y_actual = extraction_required
                    m_dot_extraction = y_actual * m_dot_actual
                    m_dot_heating = m_dot_extraction * (1 - self.OFWH_fraction)
                    m_dot_bypass = 0
                
                m_dot_LP = m_dot_actual - m_dot_extraction - m_dot_bypass
                
                # Calculate actual outputs
                power_actual = m_dot_actual * (w_HP + w_MP) / 1000 + m_dot_LP * w_LP / 1000
                heat_actual = m_dot_heating * q_heating / 1000
                if m_dot_bypass > 0:
                    heat_actual += m_dot_bypass * q_bypass / 1000
            
            # Calculate surplus/deficit
            power_surplus = power_actual - power_demand
            heat_surplus = heat_actual - heat_demand
            
            # Store hourly results
            hour_result = {
                'Hour': hour,
                'Power Demand (MW)': power_demand,
                'Heat Demand (MW)': heat_demand,
                'Power Output (MW)': power_actual,
                'Heat Output (MW)': heat_actual,
                'Power Surplus (MW)': power_surplus,
                'Heat Surplus (MW)': heat_surplus,
                'Main Flow (kg/s)': m_dot_actual,
                'Extraction Fraction': y_actual,
                'Bypass Flow (kg/s)': m_dot_bypass
            }
            
            hourly_results.append(hour_result)
        
        # Convert to DataFrame
        hourly_df = pd.DataFrame(hourly_results)
        return hourly_df

    def plot_hourly_surplus(self, hourly_df):
        """Plot hourly performance including surplus/deficit"""
        plt.figure(figsize=(15, 10))
        
        # Power plot
        plt.subplot(2, 1, 1)
        plt.plot(hourly_df['Hour'], hourly_df['Power Demand (MW)'], 'b-o', label='Demand')
        plt.plot(hourly_df['Hour'], hourly_df['Power Output (MW)'], 'r-s', label='Output')
        plt.fill_between(hourly_df['Hour'], 
                        hourly_df['Power Demand (MW)'], 
                        hourly_df['Power Output (MW)'],
                        where=(hourly_df['Power Output (MW)'] > hourly_df['Power Demand (MW)']),
                        color='green', alpha=0.3, label='Surplus')
        plt.fill_between(hourly_df['Hour'], 
                        hourly_df['Power Demand (MW)'], 
                        hourly_df['Power Output (MW)'],
                        where=(hourly_df['Power Output (MW)'] < hourly_df['Power Demand (MW)']),
                        color='red', alpha=0.3, label='Deficit')
        plt.title('Hourly Electricity Performance')
        plt.xlabel('Hour of Day')
        plt.ylabel('Power (MW)')
        plt.grid(True)
        plt.legend()
        plt.xticks(range(0, 24, 2))
        
        # Heat plot
        plt.subplot(2, 1, 2)
        plt.plot(hourly_df['Hour'], hourly_df['Heat Demand (MW)'], 'b-o', label='Demand')
        plt.plot(hourly_df['Hour'], hourly_df['Heat Output (MW)'], 'r-s', label='Output')
        plt.fill_between(hourly_df['Hour'], 
                        hourly_df['Heat Demand (MW)'], 
                        hourly_df['Heat Output (MW)'],
                        where=(hourly_df['Heat Output (MW)'] > hourly_df['Heat Demand (MW)']),
                        color='green', alpha=0.3, label='Surplus')
        plt.fill_between(hourly_df['Hour'], 
                        hourly_df['Heat Demand (MW)'], 
                        hourly_df['Heat Output (MW)'],
                        where=(hourly_df['Heat Output (MW)'] < hourly_df['Heat Demand (MW)']),
                        color='red', alpha=0.3, label='Deficit')
        plt.title('Hourly Heat Performance')
        plt.xlabel('Hour of Day')
        plt.ylabel('Heat (MW)')
        plt.grid(True)
        plt.legend()
        plt.xticks(range(0, 24, 2))
        
        plt.tight_layout()
        plt.show()
        
        # Additional plot for control parameters
        plt.figure(figsize=(12, 6))
        plt.plot(hourly_df['Hour'], hourly_df['Extraction Fraction'], 'b-o', label='Extraction Fraction')
        plt.plot(hourly_df['Hour'], hourly_df['Bypass Flow (kg/s)'] / hourly_df['Main Flow (kg/s)'], 
                'r-s', label='Bypass Fraction')
        plt.title('Hourly Control Parameters')
        plt.xlabel('Hour of Day')
        plt.ylabel('Fraction')
        plt.grid(True)
        plt.legend()
        plt.xticks(range(0, 24, 2))
        plt.tight_layout()
        plt.show()
        
        # Summary statistics
        total_power_generated = hourly_df['Power Output (MW)'].sum()
        total_power_demand = hourly_df['Power Demand (MW)'].sum()
        total_heat_generated = hourly_df['Heat Output (MW)'].sum()
        total_heat_demand = hourly_df['Heat Demand (MW)'].sum()
        
        print(f"Daily Power Generation: {total_power_generated:.2f} MWh")
        print(f"Daily Power Demand: {total_power_demand:.2f} MWh")
        print(f"Net Power Surplus: {total_power_generated - total_power_demand:.2f} MWh")
        print(f"Daily Heat Generation: {total_heat_generated:.2f} MWh")
        print(f"Daily Heat Demand: {total_heat_demand:.2f} MWh")
        print(f"Net Heat Surplus: {total_heat_generated - total_heat_demand:.2f} MWh")

# Add these methods to the CHPSystem class, and then add this to the main function:

# Calculate and plot hourly performance
hourly_df = chp.calculate_hourly_performance()
chp.plot_hourly_surplus(hourly_df)

# Save hourly data to CSV for further analysis
hourly_df.to_csv('chp_hourly_performance.csv', index=False)
print("Hourly performance data saved to 'chp_hourly_performance.csv'")
def check_ofwh_quality_control(self):
    """
    Perform a sensitivity analysis on OFWH operation
    This helps determine how to get better OFWH performance
    """
    states = self.states
    print("\n=== OFWH Quality Control Analysis ===")
    
    # Get extraction pressure and saturation properties
    P_ext = self.P_extraction
    T_sat = PropsSI('T', 'P', P_ext, 'Q', 0, 'Water')
    h_sat_liquid = PropsSI('H', 'P', P_ext, 'Q', 0, 'Water')
    h_sat_vapor = PropsSI('H', 'P', P_ext, 'Q', 1, 'Water')
    
    # Get state properties
    h15 = states[15]['h']  # Extraction steam
    h9 = states[9]['h']    # Feedwater
    
    print(f"OFWH Operating Pressure: {P_ext/1e6:.3f} MPa")
    print(f"Saturation Temperature: {T_sat-273.15:.2f} °C")
    print(f"Incoming Steam Enthalpy (h15): {h15/1000:.2f} kJ/kg")
    print(f"Incoming Feedwater Enthalpy (h9): {h9/1000:.2f} kJ/kg")
    
    print("\nOFWH Flow Rate Sensitivity Analysis:")
    print("Effect of OFWH fraction on outlet state")
    
    # Table header
    print("\n{:<15} {:<15} {:<15} {:<15} {:<15}".format(
        "OFWH Fraction", "Outlet h (kJ/kg)", "Outlet T (°C)", "Quality", "State"
    ))
    print("-" * 75)
    
    # Try different OFWH fractions
    fractions = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
    
    # Test with extraction fraction from normal operation
    if hasattr(self, 'results') and 'normal' in self.results:
        extraction_fraction = self.results['normal']['Extraction Fraction']
    else:
        extraction_fraction = 0.6  # Default assumption
    
    # For flow calculations
    m_dot_main = self.m_dot_main
    m_dot_extraction = extraction_fraction * m_dot_main
    m_dot_feedwater = m_dot_main - m_dot_extraction
    
    for ofwh_frac in fractions:
        # Calculate OFWH flow with this fraction
        m_dot_to_OFWH = m_dot_extraction * ofwh_frac
        
        # Calculate outlet enthalpy (if proportions change)
        if m_dot_to_OFWH + m_dot_feedwater > 0:  # Avoid division by zero
            h10_calc = (m_dot_to_OFWH * h15 + m_dot_feedwater * h9) / (m_dot_to_OFWH + m_dot_feedwater)
            T10_calc = PropsSI('T', 'P', P_ext, 'H', h10_calc, 'Water')
            
            # Determine state
            if h10_calc <= h_sat_liquid:
                state = "Liquid"
                quality = 0
            elif h10_calc >= h_sat_vapor:
                state = "Vapor"
                quality = 1
            else:
                state = "Two-phase"
                quality = (h10_calc - h_sat_liquid) / (h_sat_vapor - h_sat_liquid)
            
            # Print results row
            print("{:<15.2f} {:<15.2f} {:<15.2f} {:<15.4f} {:<15}".format(
                ofwh_frac, h10_calc/1000, T10_calc-273.15, quality, state
            ))
        else:
            print(f"{ofwh_frac:.2f} - Invalid flow configuration")
    
    # Find minimum fraction needed for liquid state
    min_fraction_for_liquid = None
    for ofwh_frac in [i/100 for i in range(5, 101)]:  # 0.05 to 1.00 in steps of 0.01
        m_dot_to_OFWH = m_dot_extraction * ofwh_frac
        if m_dot_to_OFWH + m_dot_feedwater > 0:
            h10_calc = (m_dot_to_OFWH * h15 + m_dot_feedwater * h9) / (m_dot_to_OFWH + m_dot_feedwater)
            if h10_calc <= h_sat_liquid:
                min_fraction_for_liquid = ofwh_frac
                break
    
    if min_fraction_for_liquid is not None:
        print(f"\nMinimum OFWH Fraction for Liquid Outlet: {min_fraction_for_liquid:.2f}")
        if min_fraction_for_liquid > self.OFWH_fraction:
            print(f"RECOMMENDATION: Increase OFWH fraction from {self.OFWH_fraction:.2f} to at least {min_fraction_for_liquid:.2f}")
    else:
        print("\nCannot achieve liquid outlet with any reasonable OFWH fraction")
        print("RECOMMENDATION: Consider redesigning the system or adding subcooling")
    
    # Check current configuration
    current_h10 = (m_dot_extraction * self.OFWH_fraction * h15 + 
                   m_dot_feedwater * h9) / (m_dot_extraction * self.OFWH_fraction + m_dot_feedwater)
    
    print(f"\nCurrent OFWH Fraction: {self.OFWH_fraction:.2f}")
    if current_h10 <= h_sat_liquid:
        subcooling = (h_sat_liquid - current_h10) / 1000
        print(f"Current configuration produces subcooled liquid with margin of {subcooling:.2f} kJ/kg")
    else:
        quality = (current_h10 - h_sat_liquid) / (h_sat_vapor - h_sat_liquid)
        print(f"Current configuration produces two-phase mixture with quality {quality:.4f}")
    
    return {
        'min_fraction_for_liquid': min_fraction_for_liquid,
        'current_h10': current_h10,
        'is_liquid': current_h10 <= h_sat_liquid
    }
# Add this to your main code or run_analysis method
ofwh_qc = chp.check_ofwh_quality_control()
def plot_daily_demand(self, demand_df):
    """Create an enhanced stackplot visualization of daily demand profiles"""
    # Set a modern aesthetic style
    plt.style.use('seaborn-v0_8-whitegrid')
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))
    
    hours = demand_df['Hour']
    
    # Electricity demand stackplot (using a gradient effect)
    # Create a baseline of zeros for the stackplot
    base_zeros = np.zeros_like(demand_df['Electricity Demand (MW)'])
    
    # Colormap for electricity (blue gradient)
    elec_cmap = plt.cm.Blues
    
    ax1.stackplot(hours, 
                 [base_zeros, demand_df['Electricity Demand (MW)']],
                 colors=[elec_cmap(0.1), elec_cmap(0.7)],
                 labels=['', 'Electricity Demand'])
    
    # Add a line on top for emphasis
    ax1.plot(hours, demand_df['Electricity Demand (MW)'], 
             color=elec_cmap(0.9), linewidth=2.5)
    
    # Add peak demand label
    max_elec = demand_df['Electricity Demand (MW)'].max()
    max_hour = demand_df.loc[demand_df['Electricity Demand (MW)'].idxmax(), 'Hour']
    ax1.annotate(f'Peak: {max_elec:.1f} MW',
                xy=(max_hour, max_elec),
                xytext=(max_hour-2, max_elec+5),
                arrowprops=dict(arrowstyle='->'),
                fontsize=10)
    
    ax1.set_title('Daily Electricity Demand Profile', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Hour of Day', fontsize=12)
    ax1.set_ylabel('Demand (MW)', fontsize=12)
    ax1.set_xlim(0, 23)
    ax1.set_xticks(range(0, 24, 3))
    ax1.grid(True, alpha=0.3)
    
    # Heat demand stackplot (using a gradient effect)
    # Colormap for heat (red gradient)
    heat_cmap = plt.cm.Reds
    
    ax2.stackplot(hours, 
                 [base_zeros, demand_df['Heat Demand (MW)']],
                 colors=[heat_cmap(0.1), heat_cmap(0.7)],
                 labels=['', 'Heat Demand'])
    
    # Add a line on top for emphasis
    ax2.plot(hours, demand_df['Heat Demand (MW)'], 
             color=heat_cmap(0.9), linewidth=2.5)
    
    # Add peak demand label
    max_heat = demand_df['Heat Demand (MW)'].max()
    max_hour = demand_df.loc[demand_df['Heat Demand (MW)'].idxmax(), 'Hour']
    ax2.annotate(f'Peak: {max_heat:.1f} MW',
                xy=(max_hour, max_heat),
                xytext=(max_hour-2, max_heat+5),
                arrowprops=dict(arrowstyle='->'),
                fontsize=10)
    
    ax2.set_title('Daily Heat Demand Profile', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Hour of Day', fontsize=12)
    ax2.set_ylabel('Demand (MW)', fontsize=12)
    ax2.set_xlim(0, 23)
    ax2.set_xticks(range(0, 24, 3))
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('daily_demand_profiles.png', dpi=300, bbox_inches='tight')
    plt.show()

    def plot_production_demand_surplus(self, hourly_df):
        """Create comprehensive visualizations of CHP production, demand, and surplus"""
        # Set a modern aesthetic style
        plt.style.use('seaborn-v0_8-whitegrid')
        
        # Create figure with 2 subplots (electricity and heat)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 14))
        
        hours = hourly_df['Hour']
        
        # 1. ELECTRICITY PLOT
        # Calculate surplus and deficit
        power_surplus = hourly_df['Power Output (MW)'] - hourly_df['Power Demand (MW)']
        power_surplus_positive = power_surplus.copy()
        power_surplus_positive[power_surplus_positive < 0] = 0
        power_deficit = power_surplus.copy()
        power_deficit[power_deficit > 0] = 0
        
        # Base demand area
        ax1.fill_between(hours, 0, hourly_df['Power Demand (MW)'], 
                        color='lightsteelblue', alpha=0.7, label='Demand')
        
        # Output line
        ax1.plot(hours, hourly_df['Power Output (MW)'], 
                color='darkblue', linewidth=3, label='CHP Output')
        
        # Surplus and deficit areas
        ax1.fill_between(hours, hourly_df['Power Demand (MW)'], 
                        hourly_df['Power Output (MW)'],
                        where=(hourly_df['Power Output (MW)'] > hourly_df['Power Demand (MW)']),
                        color='green', alpha=0.5, label='Surplus')
        
        ax1.fill_between(hours, hourly_df['Power Demand (MW)'], 
                        hourly_df['Power Output (MW)'],
                        where=(hourly_df['Power Output (MW)'] < hourly_df['Power Demand (MW)']),
                        color='red', alpha=0.5, label='Deficit')
        
        # Annotate total surplus
        total_power_surplus = power_surplus_positive.sum()
        ax1.text(0.02, 0.95, f'Total Daily Surplus: {total_power_surplus:.1f} MWh', 
                transform=ax1.transAxes, fontsize=12, fontweight='bold',
                bbox=dict(facecolor='white', alpha=0.7, boxstyle='round,pad=0.5'))
        
        ax1.set_title('Electricity Production, Demand and Surplus', fontsize=16, fontweight='bold')
        ax1.set_xlabel('Hour of Day', fontsize=14)
        ax1.set_ylabel('Power (MW)', fontsize=14)
        ax1.set_xlim(0, 23)
        ax1.set_xticks(range(0, 24, 2))
        ax1.legend(loc='lower right', fontsize=12)
        ax1.grid(True, alpha=0.3)
        
        # Add statistics table
        stats_text = (
            f"Statistics:\n"
            f"Peak Demand: {hourly_df['Power Demand (MW)'].max():.1f} MW\n"
            f"Peak Output: {hourly_df['Power Output (MW)'].max():.1f} MW\n"
            f"Total Demand: {hourly_df['Power Demand (MW)'].sum():.1f} MWh\n"
            f"Total Generation: {hourly_df['Power Output (MW)'].sum():.1f} MWh\n"
            f"Max Surplus: {power_surplus.max():.1f} MW"
        )
        ax1.text(0.72, 0.05, stats_text, transform=ax1.transAxes, fontsize=10,
                bbox=dict(facecolor='white', alpha=0.7, boxstyle='round,pad=0.5'))
        
        # 2. HEAT PLOT
        # Calculate surplus and deficit
        heat_surplus = hourly_df['Heat Output (MW)'] - hourly_df['Heat Demand (MW)']
        heat_surplus_positive = heat_surplus.copy()
    heat_surplus_positive[heat_surplus_positive < 0] = 0
    heat_deficit = heat_surplus.copy()
    heat_deficit[heat_deficit > 0] = 0
    
    # Base demand area
    ax2.fill_between(hours, 0, hourly_df['Heat Demand (MW)'], 
                    color='mistyrose', alpha=0.7, label='Demand')
    
    # Output line
    ax2.plot(hours, hourly_df['Heat Output (MW)'], 
            color='darkred', linewidth=3, label='CHP Output')
    
    # Surplus and deficit areas
    ax2.fill_between(hours, hourly_df['Heat Demand (MW)'], 
                    hourly_df['Heat Output (MW)'],
                    where=(hourly_df['Heat Output (MW)'] > hourly_df['Heat Demand (MW)']),
                    color='green', alpha=0.5, label='Surplus')
    
    ax2.fill_between(hours, hourly_df['Heat Demand (MW)'], 
                    hourly_df['Heat Output (MW)'],
                    where=(hourly_df['Heat Output (MW)'] < hourly_df['Heat Demand (MW)']),
                    color='red', alpha=0.5, label='Deficit')
    
    # Annotate total surplus
    total_heat_surplus = heat_surplus_positive.sum()
    ax2.text(0.02, 0.95, f'Total Daily Surplus: {total_heat_surplus:.1f} MWh', 
            transform=ax2.transAxes, fontsize=12, fontweight='bold',
            bbox=dict(facecolor='white', alpha=0.7, boxstyle='round,pad=0.5'))
    
    ax2.set_title('Heat Production, Demand and Surplus', fontsize=16, fontweight='bold')
    ax2.set_xlabel('Hour of Day', fontsize=14)
    ax2.set_ylabel('Heat (MW)', fontsize=14)
    ax2.set_xlim(0, 23)
    ax2.set_xticks(range(0, 24, 2))
    ax2.legend(loc='lower right', fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    # Add statistics table
    stats_text = (
        f"Statistics:\n"
        f"Peak Demand: {hourly_df['Heat Demand (MW)'].max():.1f} MW\n"
        f"Peak Output: {hourly_df['Heat Output (MW)'].max():.1f} MW\n"
        f"Total Demand: {hourly_df['Heat Demand (MW)'].sum():.1f} MWh\n"
        f"Total Generation: {hourly_df['Heat Output (MW)'].sum():.1f} MWh\n"
        f"Max Surplus: {heat_surplus.max():.1f} MW"
    )
    ax2.text(0.72, 0.05, stats_text, transform=ax2.transAxes, fontsize=10,
            bbox=dict(facecolor='white', alpha=0.7, boxstyle='round,pad=0.5'))
    
    # Add a third subplot with extraction rate and bypass flow
    ax3 = fig.add_subplot(3, 1, 3)
    
    # Plot extraction fraction
    ax3.plot(hours, hourly_df['Extraction Fraction'], 
            color='purple', linewidth=2.5, marker='o', label='Extraction Fraction')
    
    # Plot bypass flow fraction
    bypass_fraction = hourly_df['Bypass Flow (kg/s)'] / hourly_df['Main Flow (kg/s)']
    ax3.plot(hours, bypass_fraction, 
            color='orange', linewidth=2.5, marker='s', label='Bypass Fraction')
    
    ax3.set_title('CHP Control Parameters', fontsize=16, fontweight='bold')
    ax3.set_xlabel('Hour of Day', fontsize=14)
    ax3.set_ylabel('Fraction', fontsize=14)
    ax3.set_xlim(0, 23)
    ax3.set_xticks(range(0, 24, 2))
    ax3.set_ylim(0, 1)
    ax3.legend(loc='upper right', fontsize=12)
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('chp_production_demand_surplus.png', dpi=300, bbox_inches='tight')
    plt.show()
    
# Replace the Sankey diagram section in plot_production_demand_surplus with this:
    
    # Create additional plot: Daily energy flow Sankey diagram
    try:
        from matplotlib.sankey import Sankey
        print("Successfully imported Sankey module")
        
        # Print flow values for debugging
        total_fuel_input = hourly_df['Power Output (MW)'].sum() + hourly_df['Heat Output (MW)'].sum()
        print(f"Total fuel input: {total_fuel_input:.2f} MWh")
        total_power = hourly_df['Power Output (MW)'].sum()
        print(f"Total power: {total_power:.2f} MWh")
        total_heat = hourly_df['Heat Output (MW)'].sum()
        print(f"Total heat: {total_heat:.2f} MWh")
        power_demand = hourly_df['Power Demand (MW)'].sum()
        print(f"Power demand: {power_demand:.2f} MWh")
        heat_demand = hourly_df['Heat Demand (MW)'].sum()
        print(f"Heat demand: {heat_demand:.2f} MWh")
        power_surplus = max(0, total_power - power_demand)
        print(f"Power surplus: {power_surplus:.2f} MWh")
        heat_surplus = max(0, total_heat - heat_demand)
        print(f"Heat surplus: {heat_surplus:.2f} MWh")
        
        # Try a simpler Sankey diagram first
        plt.figure(figsize=(10, 6))
        sankey = Sankey(ax=plt.gca(), scale=0.01, offset=0.2)
        
        # Add simple flow
        sankey.add(flows=[100, -40, -60],  # Simplified values 
                 labels=['Fuel Input', 'Electricity', 'Heat'],
                 orientations=[0, 1, -1])
        
        sankey.finish()
        plt.title('Basic Energy Flow Diagram')
        plt.savefig('basic_sankey.png')
        plt.show()
        
        # Now try the full diagram if the simple one works
        plt.figure(figsize=(12, 8))
        sankey = Sankey(ax=plt.gca(), scale=0.01, offset=0.2, head_angle=120, margin=0.4)
        
        # Use scaled values to ensure diagram renders properly
        # Scale factor (optional)
        scale = 1.0
        
        # Add first flow
        sankey.add(flows=[total_fuel_input*scale, -total_power*scale, -total_heat*scale],
                  labels=['Fuel\nInput', 'Electricity\nGeneration', 'Heat\nGeneration'],
                  orientations=[0, 1, -1],
                  pathlengths=[0.25, 0.25, 0.25],
                  colors=['#c9c9c9', '#4b86b4', '#d7263d'])
        
        # Continue with the rest of your diagram...
        
    except Exception as e:
        print(f"Sankey diagram could not be created. Error: {e}")
        import traceback
        traceback.print_exc()  # Print full error traceback