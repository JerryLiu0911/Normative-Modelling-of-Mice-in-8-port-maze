## This is a first draft of the 8-port behavioural model. 
## Potential updates include updating the model to include fitting methods etc.
''' We assume that the port is already aligned to the correct port, i.e. theta=0 is the correct port. This is the convention held for the rest of the script
# Numbering of the ports will follow clockwise from the correct port, with theta=n*pi/4 '''

import numpy as np
# ---- Recording format (structure of arrays; JAX-friendly) ----
KIND_POKE, KIND_STOP, KIND_CAP = 0, 1, 2 # Default kinds of records. POKE = 0, STOP = 1, CAP = 2. These are used to indicate the type of record in the simulation data.
FIELDS = {"port": np.int32, "kind": np.int32, "trial": np.int32,
          "t": np.float32, "conf": np.float32, "water": np.bool_, "V": np.float32, "W": np.float32} # The fields of the simulation data. Each field is a numpy array of the specified type.

# To output with JAX, needs fixed size recordings. However, since the number of pokes between sessions is variable,
# The pad_session function allows us to adds invalid steps using the 'valid' field, padding the session to a fixed length.
def pad_session(cols, max_steps):
    """Pad every column to length max_steps; 'valid' marks real records."""
    n = len(cols["kind"])
    assert n <= max_steps
    out = {}
    for k, dt in FIELDS.items():
        fill = -1 if k in ("port", "kind", "trial") else 0
        arr = np.full((max_steps, *cols[k].shape[1:]), fill, dtype=dt)
        arr[:n] = cols[k][:max_steps]
        out[k] = arr
    out["valid"] = np.arange(max_steps) < n
    return out

def save_session(path, cols):
    np.savez(path, **cols)

def load_session(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}

def pokes_only(cols):
    """Real pokes only (drops STOP / cap records and padding)."""
    m = cols["valid"] & (cols["kind"] == KIND_POKE)
    return {k: v[m] for k, v in cols.items()}

### Helper functions

def sigmoid(x):
    """Computes the sigmoid function."""
    return np.tanh(x/2)*0.5 + 0.5

def softmax(x, beta):
    """Computes the softmax function with temperature parameter beta."""
    e_x = np.exp(beta * (x - np.max(x)))
    return e_x / e_x.sum()

def von_mises(num_port, kappa, mu=0):
    """Computes the von Mises probability mass function centered at mu, defaulted to the correct port (0)."""
    a = kappa * np.cos(2 * np.pi * (np.arange(num_port) - mu) / num_port)
    f = np.exp(a - a.max())
    return np.array(f / f.sum())

def random_argmax(values, rng, rtol=1e-9, atol=0.0):
    """Argmax with uniform random tie-breaking among (numerically) equal maxima."""
    ties = np.flatnonzero(np.isclose(values, values.max(), rtol=rtol, atol=atol))
    return rng.choice(ties)
class environment:
    """Environment class for the 8-port model. This simulates the environment for a specific recall session,
    up until the first water is received.
        Args:
            min_trials: The minimum number of trials until water is available.
            trial_time_max: The maximum time for each trial.
            max_trials: The maximum number of trials.
            poke_interval: The time it takes for the agent to poke a port.
            radius: The radius of the circular arrangement of ports.
        """
    def __init__(self,params):
        self._min_trials = params['min_trials'] # minimum number of trials until water is available
        self.max_trials = params['max_trials'] # Arbitrary maximum 
        self.trial_time_max = params['trial_time_max']  # Based on experiment setup
        self.num_ports = params['num_ports']
        self.poke_interval = params['poke_interval']
        self.radius = params['radius']
        self._alpha = params['alpha']  # Arbitrary scaling factor for distance to time conversion (1/velocity)
    
    def respondToPoke(self, port, current_trial):
        """Responds to a poke at a given port. Returns True if the poke is at the correct port, False otherwise.
        Args:
            port: The port that was poked.
            current_trial: The current trial number.
        Returns:
            True if the poke is at the correct port, False otherwise."""
        return current_trial >= self._min_trials and port == 0  # Assuming port 0 is the correct port
        
    def distance(self, target_port, prev_port, rng):
        if type(prev_port) is np.ndarray:  # If prev_port is a position vector (i.e. if this is the beginning trial position), compute the distance in Euclidean space
            target_loc = (self.radius * np.cos(target_port *2* np.pi / self.num_ports), self.radius * np.sin(target_port * np.pi * 2 / self.num_ports))
            return np.linalg.norm(np.array(target_loc-prev_port))
        """Computes the distance between two ports in the 8-port model."""
        return min(abs(prev_port - target_port), self.num_ports - abs(prev_port - target_port))*(2 * np.pi / self.num_ports)*self.radius  # Each port is pi/4 radians apart

    def generate_start_position(self, rng):
        """Generates random starting positions for the mice."""
        r, phi = self.radius * np.sqrt(rng.random()), 2 * np.pi * rng.random()
        return np.array([r * np.cos(phi), r * np.sin(phi)])

        # Based on the
        # Placeholder for the actual l(t) implementation
        # This should be replaced with the actual logic for the 8-port model

    def timestamp(self, port, previous_port, t_in_trial, rng):
        """Returns the timestamp of the poke and the total time spent in the trial.
        This is a placeholder until we have the actual timestamps from the data.
        Args:
            port: The port that was poked.
            previous_port: The previous port that was poked.
            current_trial: The current trial number.
            t_sum: The total time spent in the current trial.

        Returns:
            The updated total time spent in the trial.
        t: The timestamp of the poke."""

        t_in_trial += self.distance(port, previous_port, rng) * self._alpha + self.poke_interval  # Add the time taken to move to the port and the poke interval
        return t_in_trial

class agent:
    """Stateless agent class for the 8-port model. This simulates the agent's behavior in the environment."""
    def __init__(self, params):
        self.rho = params['rho']
        self.sigma = params['sigma']

        self._q2 =  params['q2'] # Arbitrary value for q2
        self._trial_time_max = params['trial_time_max'] # Arbitrary threshold for time gate
        self._beta2 = params['beta2'] # Strngth of time_gate firing

        self._beta = params['beta']  # Arbitrary value for beta
        self._lambda_r = params['lambda_r']  # Arbitrary value for clockwise(right)
        self._lambda_l = params['lambda_l']  # Arbitrary value for counter-clockwise(left)
        self._alpha = params['alpha']  # Arbitrary value for alpha
        self._poke_interval = params['poke_interval']  # Arbitrary value for poke_interval
        self._poke_energy = params['poke_energy']  # Arbitrary value for poke_energy


        self.env = params['env']  # Environment parameters, including number of ports and radius
        self.num_ports = self.env['num_ports']
        self.radius = self.env['radius']

    def marginal(self, belief_states):
        """Computes the marginal distribution over ports given the belief states.
        Args:
            belief_states: The current belief states.
            current_trial: The current trial number.
        Returns:
            The marginal distribution over ports."""
        return belief_states.sum(axis=1)

    def terminal(self, belief_states, current_trial):
        """Computes the unnormalised terminal distribution over ports given the belief states.
        Args:
            belief_states: The current belief states.
            current_trial: The current trial number.
        Returns:
            The terminal distribution over ports."""
        mask = np.arange(belief_states.shape[1]) <= current_trial 
        return (belief_states * mask).sum(axis=1)

    def signed_distance(self, target_port, prev_port):
        """The agent's perception/prediction of the distance between two ports. Signed for + clockwise, - counter-clockwise."""
        if type(prev_port) is np.ndarray:  # If prev_port is a position vector, compute the distance in Euclidean space
            target_loc = (self.radius * np.cos(target_port *2* np.pi / self.num_ports), self.radius * np.sin(target_port * np.pi * 2 / self.num_ports))
            return np.linalg.norm(np.array(target_loc-prev_port))
        """Computes the signed distance between two ports in the 8-port model."""
        distance = min(abs(prev_port - target_port), self.num_ports - abs(prev_port - target_port))
        direction = 1 if (prev_port + distance) % self.num_ports == target_port else -1 # if min distance is not the clockwise one (target-prev), then counter-clockwise. Defaults to clockwise for antipodal.
        return direction * distance *(2 * np.pi / self.num_ports)*self.radius  # Each port is pi/4 radians apart


    def policy(self, beliefs, current_time, current_trial, current_position, rng):
        """Computes the policy for the agent given the belief states and the current trial number.
        Args:
            beliefs: The current belief states.
            current_trial: The current trial number.
            current_position: The current position of the agent.
            rng: The random number generator.
        Returns:
            The chosen port and its confidence, as well as the decisions used to make it : the objective function V_n and the terminal probability W_n."""

        normalized_terminal = self.terminal(beliefs, current_trial)

        signed_distance = np.array([self.signed_distance(port, current_position) for port in range(self.num_ports)])  # Compute the distance to each port
        if current_position is np.ndarray:  # If the current position is None, we assume the agent is at the center of the arena, and the distance to each port is equal to the radius of the arena.
            distance_term = signed_distance*(self._lambda_r+self._lambda_l)/2
          # Compute the distance to each port
        else: 
            distance_term = np.array([min(self._lambda_r, self._lambda_l) * signed_distance[port] if np.isclose(abs(signed_distance[port]), np.pi * self.radius) else self._lambda_l * signed_distance[port] if signed_distance[port] < 0 else -self._lambda_l*signed_distance[port] for port in range(self.num_ports)])  # Compute the distance term for each port
        # Mechanism 2 inspired time cost:
        # Compute the time cost for each port
        eta = np.array([current_time + self._poke_interval + self._alpha*signed_distance[port] for port in range(self.num_ports)])  # Compute the time cost for each port
        time_cost = eta - self._trial_time_max 
        time_term = self._q2*sigmoid(self._beta2 * time_cost)  # Compute the time cost term for each port

        V_n = normalized_terminal*(1 - time_term) - distance_term - self._poke_energy # Compute the value function for each port and the "no poke" option

        port = rng.choice(self.num_ports+1, p=softmax(np.append(V_n, 0), self._beta))  # Choose the port with softmax policy, V_n(port=8)=0=STOP
        
        # Get the confidence of the chosen port
        confidence = self.marginal(beliefs)[port] if port < self.num_ports else None
        
        return port, confidence, V_n, normalized_terminal
        
    def update(self, belief_states, port, current_trial):
        """Updates the belief states based on the observed outcome.
        Args:
            belief_states: The current belief states.
            port: The port that was poked.
            current_trial: The current trial number.
        Returns:
            The updated belief states."""

        A = self.rho + (1 - self.rho) * (np.arange(belief_states.shape[0]) == port)                    # (8,)
        B = self.sigma + (1 - self.sigma) * (np.arange(belief_states.shape[1]) <= current_trial)              # (K,)  same index convention as your mask
        belief_states = belief_states * (1 - np.outer(A, B))
        
        if belief_states.sum() != 0:
            belief_states /= belief_states.sum()

        return belief_states
class belief_states:
    
    def __init__(self, params):
        self.n_ports = params['n_ports']
        self.T = params['T'] #The prior belief that min_trials is <= some maximum number of trials. This is the prior belief that the agent has about the environment, and is used to initialize the belief states.
        self.f_theta = params['f_theta'] #probability dist as a vector
        self.g_phi = params['g_phi'] #probability dist as a vector
        self.state = self._initialize(self.f_theta, self.g_phi)

    @property
    def f_theta(self):
        return self._f_theta

    @f_theta.setter
    def f_theta(self, distribution):
        """Sets the f_theta distribution and checks if it is valid."""
        if distribution.shape != (self.n_ports,):
            raise ValueError("f_theta must be a numpy array of size 1*8")
        if not np.allclose(distribution.sum(), 1):
            raise ValueError("f_theta must be a valid probability distribution")
        self._f_theta = distribution

    @property
    def g_phi(self):
        return self._g_phi

    @g_phi.setter
    def g_phi(self, distribution):
        """Sets the g_phi distribution and checks if it is valid."""
        if distribution.shape != (self.T,):
            raise ValueError("g_phi must be a numpy array of size 1*20, over the 20 trials")
        if not np.allclose(distribution.sum(), 1):
            raise ValueError("g_phi must be a valid probability distribution")
        self._g_phi = distribution

    def _initialize(self, f_theta, g_phi):
        return np.outer(f_theta, g_phi)

    def update(self, new_state):
        self.state = new_state

    def get_state(self):
        return self.state


class simulation:
    def __init__(self, params_env, params_agent, params_beliefs, seed=0):
        self.rng = np.random.default_rng(seed)
        self.params_env = params_env
        self.params_beliefs = params_beliefs
        self.params_agent = params_agent

    def run(self):

        self.environment = environment(self.params_env)
        self.agent = agent(self.params_agent)
        self.belief_states = belief_states(self.params_beliefs)  # Reset belief states for each run

                #Draw the min_water trial from the prior distribution g_phi, if it is not provided in the environment parameters. 
        if self.params_env.get('min_trials') is None:
            g_env = np.asarray(self.params_env['g_env'])
            self.environment._min_trials = int(self.rng.choice(len(g_env), p=g_env))
        
        self.min_trials = self.environment._min_trials
        
        rec = {k: [] for k in FIELDS} # Initialize the record dictionary to store simulation data
        def record(kind, port, trial, t, conf, water, V_n, W_n):
            rec["kind"].append(kind)
            rec["port"].append(-1 if port is None else int(port))
            rec["trial"].append(trial)
            rec["t"].append(t)
            rec["conf"].append(0.0 if conf is None else float(conf))   # 0.0 = not applicable; use 'kind'
            rec["water"].append(bool(water))
            rec["V"].append(np.append(V_n, 0))
            rec["W"].append(W_n)

        STOP_port = self.agent.num_ports # port 8 is the "stop" option, which is not a real port, but is used to indicate that the agent has decided to stop poking and end the trial. 
        current_trial, t_in_trial, w_t = 0, 0.0, False
        trigger_zone = self.environment.generate_start_position(self.rng)
        last_port = None
        
        def new_trial():
            nonlocal current_trial, t_in_trial, trigger_zone, last_port
            current_trial += 1
            t_in_trial = 0.0
            trigger_zone = self.environment.generate_start_position(self.rng)
            last_port = None

        """Run the simulation. Currently returns a list of tuples (poke, trial) """
        while not w_t :

            current_position = last_port if last_port is not None else trigger_zone   # xy start or last port index
            
            port_to_poke, confidence, V_n, W_n = self.agent.policy(self.belief_states.get_state(), t_in_trial, current_trial, current_position, self.rng) #Port and confidence for p_t given current state of beliefs b_{t-1}
            # Consider the starting position as a parameter to the policy
        
            if port_to_poke==STOP_port:  # If the agent decides to stop, we increment the trial and reset the time in trial
                record(KIND_STOP, None, current_trial, t_in_trial, None, False, V_n, W_n)  # proposed port, not poked
                new_trial()
                if current_trial >= self.environment.max_trials:
                    break
                continue
           
            t_sum = self.environment.timestamp(port_to_poke, current_position , t_in_trial, self.rng) 

            if t_sum >= self.environment.trial_time_max:                   # hard 4 s cap (environment)
                record(KIND_CAP, port_to_poke, current_trial, t_sum, None, False, V_n, W_n)  # proposed port, not poked
                new_trial()
                if current_trial >= self.environment.max_trials:
                    break
                continue
 
            w_t = self.environment.respondToPoke(port_to_poke, current_trial)
            record(KIND_POKE, port_to_poke, current_trial, t_sum, confidence, w_t, V_n, W_n)
            if w_t:
                break

            self.belief_states.update(self.agent.update(self.belief_states.get_state(), port_to_poke, current_trial))
            last_port, t_in_trial = port_to_poke, t_sum
 
        self.sim_data = {k: np.asarray(v, dtype=FIELDS[k]) for k, v in rec.items() if k not in ("V", "W")}  # Convert the record dictionary to a numpy array for each field, except for V and W which are handled separately
        self.sim_data["V"] = np.asarray(rec["V"], dtype=np.float32).reshape(-1, self.params_env['num_ports']+1)  # +1 for the STOP option
        self.sim_data["W"] = np.asarray(rec["W"], dtype=np.float32).reshape(-1, self.params_env['num_ports'])  # W has the same shape as the number of ports
        self.sim_data["valid"] = np.ones(len(rec["kind"]), dtype=bool)           
        print("Simulation completed. Total trials: ", current_trial)
        return self.sim_data