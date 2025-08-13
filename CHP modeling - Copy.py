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
                
            # Ensure y stays within bounds
            y = max(0.01, min(0.99, y))
        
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
        
        # Calculate heat input in boiler
        h_feedwater = ((m_dot_heating + m_dot_bypass) * states[17]['h'] + 
                     (m_dot_main - m_dot_heating - m_dot_bypass) * states[11]['h']) / m_dot_main
        q_boiler = (states[1]['h'] - h_feedwater) / 1000 * m_dot_main  # MW
        
        # Calculate heat input in reheater
        q_reheater = (states[4]['h'] - states[3]['h']) / 1000 * m_dot_main  # MW
        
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
            'Heat to Power Ratio': heat_to_power_ratio
        }
        
        self.results['normal'] = results
        return results
        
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
        y_max = 0.95  # Allow up to 95% extraction
        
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
        else:
            # Calculate the exact extraction needed
            heat_needed = self.cold_day_heat_demand
            m_dot_heating_needed = heat_needed / q_heating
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
        actual_heat_output = m_dot_heating * q_heating / 1000 + m_dot_bypass * q_bypass / 1000
        
        # Calculate heat input in boiler
        h_feedwater = ((m_dot_heating + m_dot_bypass) * states[17]['h'] + 
                     (m_dot_main - m_dot_heating - m_dot_bypass) * states[11]['h']) / m_dot_main
        q_boiler = (states[1]['h'] - h_feedwater) / 1000 * m_dot_main  # MW
        
        # Calculate heat input in reheater
        q_reheater = (states[4]['h'] - states[3]['h']) / 1000 * m_dot_main  # MW
        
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
            'Heat to Power Ratio': heat_to_power_ratio
        }
        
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
                if 'Efficiency' in key:
                    print(f"{key}: {value:.4f} ({value*100:.2f}%)")
                else:
                    print(f"{key}: {value:.2f}")
        
        if case == 'all' or case == 'cold_day':
            print("\n=== Cold Day Operation Results ===")
            for key, value in self.results['cold_day'].items():
                if 'Efficiency' in key:
                    print(f"{key}: {value:.4f} ({value*100:.2f}%)")
                else:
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

# Run the CHP system analysis
if __name__ == "__main__":
    # Create CHP system
    chp = CHPSystem()
    
    # Run analysis
    results = chp.run_analysis()
    
    # Print detailed state properties
    chp.print_state_properties()
    
    # Print results
    chp.print_results()
    
    # Generate and plot demand profiles
    demand_df = chp.generate_daily_demand_profile()
    chp.plot_daily_demand(demand_df)
    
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
