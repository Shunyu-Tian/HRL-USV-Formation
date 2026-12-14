from holoocean.command import FFTWaveCommand


class FFTWaveController:
    def __init__(
        self,
        client,
        sea_state=0,
        wind_directionality=1,
        wind_direction=90,
        foam_threshold=-0.2,
        wind_tighten=1,
        wind_speed=0.1,
        gravity=9.8,
        boat_buoyancy=1,
        wave_force=1,
        max_influence_depth=10,
        generate_new_mesh=0,
    ):
        self._client = client
        self.sea_state = sea_state
        self.wind_directionality = wind_directionality
        self.wind_tighten = wind_tighten
        self.wind_direction = wind_direction
        self.foam_threshold = foam_threshold
        self.wind_speed = wind_speed
        self.gravity = gravity
        self.boat_buoyancy = boat_buoyancy
        self.wave_force = wave_force
        self.max_influence_depth = max_influence_depth
        self.generate_new_mesh = generate_new_mesh

    def load_config(self, waves):
        wave_config = {}
        # if "wave_type" in waves:
        if "sea_state" in waves:
            self._client.command_center.enqueue_command(
                FFTWaveCommand("SeaState", waves["sea_state"])
            )
        if "wind_speed" in waves:
            wave_config["WindSpeed"] = [waves["wind_speed"], 0, 0, 0]
        if "wind_directionality" in waves:
            wave_config["WindDirectionality"] = [
                waves["wind_directionality"][0],
                waves["wind_directionality"][1],
                waves["wind_directionality"][2],
                waves["wind_directionality"][3],
            ]
        if "wind_tighten" in waves:
            wave_config["WindTighten"] = [
                waves["wind_tighten"][0],
                waves["wind_tighten"][1],
                waves["wind_tighten"][2],
                waves["wind_tighten"][3],
            ]
        if "wind_direction" in waves:
            wave_config["WindDirection"] = [waves["wind_direction"], 0, 0, 0]
        if "foam_threshold" in waves:
            wave_config["FoamThreshold"] = [waves["foam_threshold"], 0, 0, 0]
        if "wave_speed" in waves:
            wave_config["WaveSpeed"] = [waves["wave_speed"], 0, 0, 0]
        if "boat_buoyancy" in waves:
            wave_config["BoatBuoyancy"] = [waves["boat_buoyancy"], 0, 0, 0]
        if "wave_force" in waves:
            wave_config["WaveForce"] = [waves["wave_force"], 0, 0, 0]
        if "max_influence_depth" in waves:
            wave_config["MaxInfluenceDepth"] = [waves["max_influence_depth"], 0, 0, 0]
        if "generate_new_mesh" in waves:
            wave_config["GenerateNewMesh"] = [waves["generate_new_mesh"], 0, 0, 0]
        for wave_aspect, modification in wave_config.items():
            self._client.command_center.enqueue_command(
                FFTWaveCommand(
                    wave_aspect,
                    modification[0],
                    modification[1],
                    modification[2],
                    modification[3],
                )
            )

    # Generally tries to follow the WMO sea state code
    def set_sea_state(self, sea_state):
        self.sea_state = sea_state

        sea_state_to_wind = {
            1: 2,
            2: 4,
            3: 6,
            4: 8,
            5: 10,
            6: 13,
            7: 16,
            8: 20,
            9: 30,
        }

        # Default to 0.1 if sea_state not found
        wind_speed = sea_state_to_wind.get(sea_state, 0.1)

        command_to_send = FFTWaveCommand("WindSpeed", wind_speed, 0, 0, 0)
        self._client.command_center.enqueue_command(command_to_send)

    # An alternative to set_sea_state -- allows for more precise wind speed
    def set_wind_speed(self, wind_speed):
        self.wind_speed = wind_speed
        command_to_send = FFTWaveCommand("WindSpeed", wind_speed, 0, 0, 0)
        self._client.command_center.enqueue_command(command_to_send)

    # Should be a value between 0 and one -- 0 makes waves ignore wind direction 1 fully adheres
    def set_wind_directionality(self, wind_directionality):
        self.wind_directionality = wind_directionality
        command_to_send = FFTWaveCommand(
            "WindDirectionality",
            wind_directionality,
            wind_directionality,
            wind_directionality,
            wind_directionality,
        )
        self._client.command_center.enqueue_command(command_to_send)

    # This also tunes the direction of the waves -- 0 makes waves still generally follow wind direction while being a little more side to side
    # higher numbers such as 1 or 2 makes waves directly follow wind
    def set_wind_tighten(self, wind_tighten):
        self.wind_tighten = wind_tighten
        command_to_send = FFTWaveCommand(
            "WindTighten", wind_tighten, wind_tighten, wind_tighten, wind_tighten
        )
        self._client.command_center.enqueue_command(command_to_send)

    def set_wind_direction(self, wind_direction):
        self.wind_direction = wind_direction
        command_to_send = FFTWaveCommand("WindDirection", wind_direction, 0, 0, 0)
        self._client.command_center.enqueue_command(command_to_send)

    # Values between -1 and 1 work best here -- -1 being no foam 1 being max foam
    def set_foam_threshold(self, foam_threshold):
        self.foam_threshold = foam_threshold
        command_to_send = FFTWaveCommand(
            "FoamThreshold",
            foam_threshold,
            foam_threshold,
            foam_threshold,
            foam_threshold,
        )
        self._client.command_center.enqueue_command(command_to_send)

    def set_gravity(self, gravity):
        self.gravity = gravity
        command_to_send = FFTWaveCommand("WaveSpeed", gravity, 0, 0, 0)
        self._client.command_center.enqueue_command(command_to_send)

    def set_boat_buoyancy(self, boat_buoyancy):
        self.boat_buoyancy = boat_buoyancy
        command_to_send = FFTWaveCommand("BoatBuoyancy", boat_buoyancy, 0, 0, 0)
        self._client.command_center.enqueue_command(command_to_send)

    def set_wave_force(self, wave_force):
        self.wave_force = wave_force
        command_to_send = FFTWaveCommand("WaveForce", wave_force, 0, 0, 0)
        self._client.command_center.enqueue_command(command_to_send)

    def set_max_influence_depth(self, max_influence_depth):
        self.max_influence_depth = max_influence_depth
        command_to_send = FFTWaveCommand(
            "MaxInfluenceDepth", max_influence_depth, 0, 0, 0
        )
        self._client.command_center.enqueue_command(command_to_send)

    def set_generate_new_mesh(self, generate_new_mesh):
        self.generate_new_mesh = generate_new_mesh
        command_to_send = FFTWaveCommand("GenerateNewMesh", generate_new_mesh, 0, 0, 0)
        self._client.command_center.enqueue_command(command_to_send)

    def fft_sea_state(self, state):
        """Sets the sea state for the waves - follows the WMO sea state code for wave height.

        Args:
            state (:obj:`int`): 0-9 to set the sea state.
        """
        param_name = "SeaState"
        self._client.command_center.enqueue_command(FFTWaveCommand(param_name, state))

    def fft_wave_scalars(self, wave_config):
        """Configures the wave parameters with one variable. Waves can be scaled in different ways that are applied to all cascades.
        :ref:`Default Values<default-wave-values>`

        Example of Command

        .. code-block:: Python

            wave_config = {
                 "WindSpeed": 4,
                 "WaveSpeed": 3,
                 "WindDirection": 180,
            }
            env.fftwaves.wave_scalars(wave_config)

        Tunable Parameters:
                * ``FoamBlur``: Controls how fast the foam is blurred, good values are 0.1 - 2.0.
                * ``FoamFade``: Controls how fast foam is removed from the simulation, good values are 0.01 - 0.5.
                * ``FoamThreshold``: Controls when the wave becomes foamy while moving, good values are -0.5 - 0.0.
                * ``FoamInjection``: Should be left at 1 but can be reduced to give a less dense foam, good values are 0.8 - 1.0.
                * ``WindSpeed``: Controls how large the waves are, easiest method for changing wave height, good values are 0 - 30.
                * ``WindDirection``: Controls which direction the waves travel in degrees, 0 is positive Y direction.
                * ``RepeatPeriod``: Time in seconds it takes the simulation to make a full loop - default is 1000.
                * ``RoughnessPower``: Controls how smooth the waves are visually, default is 0.5.
                * ``NumRoughnessSamples``: Controls the speed of which the waves smoothen visually, default is 128 (must be an int).
                * ``WaveSpeed``: Controls the speed of the waves, also affects wave height, default is 9.8m/s.
                * ``BoatBuoyancy``: Toggles wave buoyancy for non-actor floatables, 1 to turn on, 0 to turn off.
                * ``WaveForce``: The sideways force that waves will impart on your vehicle, default is 1, large modifications can cause unexpected results.
                * ``MaxInfluenceDepth``: The maximum depth under the surface where vehicles are still influenced by waves, default value is 10m.
                * ``GenerateNewMesh``: When set to true (any integer) will generate the mesh from your vehicle into a txt file so that a new agent can be used with the wave buoyancy.

        """

        for wave_aspect, scalar in wave_config.items():
            self._client.command_center.enqueue_command(
                FFTWaveCommand(wave_aspect, scalar)
            )

    def fft_wave_cascades(self, wave_config):
        """Configures the wave parameters with four variables. Waves are made from four cascades of FFT, this allows you to set parameters for each and get more realistic waves.
        :ref:`Default Values<default-wave-values>`

        Example of Command

        .. code-block:: Python

            wave_config = {
                "WindDirectionality": [1, 1, 1, 1],
                "WindTighten": [0, 0, 0, 0]
            }
            env.fftwaves.wave_cascades(wave_config)

        Tunable Parameters:
                * ``WindDirectionality``: Controls the amount of waves going opposite to the wind direction, 1 is no opposite waves 0 is equal amounts of opposite waves.
                * ``WindTighten``: Controls the amount of perpendicular waves, 0 is more perpendicular waves and increasing reduces them.
                * ``LongWaveCutoff``: Controls the removal of long waves, goal is for different wavelengths from each cascade.
                * ``ShortWaveCutoff``: Controls the damping of short waves, goal is for different wavelengths from each cascade.
                * ``Choppiness``: Controls how much the wave crests overlap, most realistic values are 0.7 - 1.5 though increasing can be useful.
                * ``Amplitude``: Displacement scaling factor.
                * ``PatchLength``: Length of each cascade in meters.
        """
        for wave_aspect, cascade_list in wave_config.items():
            self._client.command_center.enqueue_command(
                FFTWaveCommand(
                    wave_aspect,
                    cascade_list[0],
                    cascade_list[1],
                    cascade_list[2],
                    cascade_list[3],
                )
            )
