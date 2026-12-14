"""Definition of all of the sensor information. The UE settings for sensors are such that the motion ticks happen before the sensor ticks."""

import json

import numpy as np
import holoocean

from holoocean.command import (
    RGBCameraRateCommand,
    RotateSensorCommand,
    CustomCommand,
    SendAcousticMessageCommand,
    SendOpticalMessageCommand,
    RaycastLidarRateCommand,
)
from holoocean.exceptions import HoloOceanConfigurationException
from holoocean.lcm import SensorData

# Name agents.py's _probe_shape_dtype() constructs a sensor under when it's only probing the
# resulting shared-memory buffer's (shape, dtype) -- never a real, ticking sensor. A sensor class
# whose __init__ has effects beyond building itself (e.g. AcousticBeaconSensor/OpticalModemSensor
# registering into a process-wide `instances` registry keyed by a user-configured numeric id) must
# check this and skip that side effect, or the throwaway probe permanently steals the id from the
# real sensor built moments later.
SHAPE_PROBE_SENSOR_NAME = "__shape_probe__"


class HoloOceanSensor:
    """Base class for a sensor

    Args:
        client (:class:`~holoocean.holooceanclient.HoloOceanClient`): Client
            attached to a sensor
        agent_name (:obj:`str`): Name of the parent agent
        agent_type (:obj:`str`): Type of the parent agent
        name (:obj:`str`): Name of the sensor
        config (:obj:`dict`): Configuration dictionary to pass to the engine
    """

    default_config = {}

    def __init__(
        self,
        client,
        agent_name=None,
        agent_type=None,
        name="DefaultSensor",
        config=None,
    ):
        self.name = name
        self._client = client
        self.agent_name = agent_name
        self.agent_type = agent_type
        self._buffer_name = self.agent_name + "_" + self.name

        self._sensor_data_buffer = self._client.malloc(
            self._buffer_name + "_sensor_data", self.data_shape, self.dtype
        )

        self.config = {} if config is None else config

    @property
    def sensor_data(self):
        """Get the sensor data buffer

        Returns:
            :obj:`np.ndarray` of size :obj:`self.data_shape`: Current sensor data

        """
        if self.tick_count == self.tick_every:
            return self._sensor_data_buffer
        else:
            return None

    @property
    def dtype(self):
        """The type of data in the sensor

        Returns:
            numpy dtype: Type of sensor data
        """
        raise NotImplementedError("Child class must implement this property")

    @property
    def data_shape(self):
        """The shape of the sensor data

        Returns:
            :obj:`tuple`: Sensor data shape
        """
        raise NotImplementedError("Child class must implement this property")

    def rotate(self, rotation):
        """Rotate the sensor. It will be applied in approximately three ticks.
        :meth:`~holoocean.environments.HoloOceanEnvironment.step` or
        :meth:`~holoocean.environments.HoloOceanEnvironment.tick`.)
        Multiple rotations do not accumulate.

        This will not persist after a call to reset(). If you want a persistent rotation for a sensor,
        specify it in your scenario configuration.

        Args:
            rotation (:obj:`list` of :obj:`float`): rotation for sensor (see :ref:`rotations`).
        """
        command_to_send = RotateSensorCommand(self.agent_name, self.name, rotation)
        self._client.command_center.enqueue_command(command_to_send)

    def reset(self):
        pass


########################### ORIGINAL HOLODECK SENSORS ################################
class ViewportCapture(HoloOceanSensor):
    """Captures what the viewport is seeing.

    The ViewportCapture is faster than the RGB camera, but there can only be one camera
    and it must capture what the viewport is capturing. If performance is
    critical, consider this camera instead of the RGBCamera.

    It may be useful
    to position the camera with
    :meth:`~holoocean.environments.HoloOceanEnvironment.move_viewport`.

    **Configuration**

    The ``configuration`` block (see :ref:`configuration-block`) accepts the following
    options:

    - ``CaptureWidth``: Width of captured image
    - ``CaptureHeight``: Height of captured image

    **THESE DIMENSIONS MUST MATCH THE VIEWPORT DIMENSTIONS**

    If you have configured the size of the  viewport (``window_height/width``), you must
    make sure that ``CaptureWidth/Height`` of this configuration block is set to the same
    dimensions.

    The default resolution is ``1280x720``, matching the default Viewport resolution.
    """

    sensor_type = "ViewportCapture"

    def __init__(
        self,
        client,
        agent_name,
        agent_type,
        name="ViewportCapture",
        config=None,
    ):
        self.config = {} if config is None else config

        width = 1280
        height = 720

        if "CaptureHeight" in self.config:
            height = self.config["CaptureHeight"]

        if "CaptureWidth" in self.config:
            width = self.config["CaptureWidth"]

        self.shape = (height, width, 4)

        super(ViewportCapture, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )

    @property
    def dtype(self):
        return np.uint8

    @property
    def data_shape(self):
        return self.shape


class OrientationSensor(HoloOceanSensor):
    """Gets the forward, right, and up vector for the agent.
    Note that this is based on the sensor's frame, not the agent's frame so in the IMU socket,
    it will be NED, and in COM socket it will NWU. Our provided configurations have the sensor in the IMU socket.

    Returns a 2D numpy array of

    ::

       [ [forward_x, right_x, up_x],
         [forward_y, right_y, up_y],
         [forward_z, right_z, up_z] ]

    """

    sensor_type = "OrientationSensor"

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return [3, 3]


class IMUSensor(HoloOceanSensor):
    """Inertial Measurement Unit sensor.

    Returns a 2D numpy array of::

       [ [accel_x, accel_y, accel_z],
         [ang_vel_roll,  ang_vel_pitch, ang_vel_yaw],
         [accel_bias_x, accel_bias_y, accel_bias_z],
         [ang_vel_bias_roll,  ang_vel_bias_pitch, ang_vel_bias_yaw]    ]


    where the accleration components are in m/s and the angular velocity is in rad/s.

    **Configuration**

    The ``configuration`` block (see :ref:`configuration-block`) accepts the
    following options:

    - ``AccelSigma``/``AccelCov``: Covariance/Std for acceleration component. Can be scalar, 3-vector or 3x3-matrix. Set one or the other. Defaults to 0 => no noise.
    - ``AngVelSigma``/``AngVelCov``: Covariance/Std for angular velocity component. Can be scalar, 3-vector or 3x3-matrix. Set one or the other. Defaults to 0 => no noise.
    - ``AccelBiasSigma``/``AccelBiasCov``: Covariance/Std for acceleration bias component. Can be scalar, 3-vector or 3x3-matrix. Set one or the other. Defaults to 0 => no noise.
    - ``AngVelBiasSigma``/``AngVelBiasCov``: Covariance/Std for acceleration bias component. Can be scalar, 3-vector or 3x3-matrix. Set one or the other. Defaults to 0 => no noise.
    - ``ReturnBias``: Whether the sensor should return the bias along with accel/ang. vel. Defaults to false.

    """

    sensor_type = "IMUSensor"

    def __init__(self, client, agent_name, agent_type, name="IMUSensor", config=None):
        self.config = {} if config is None else config

        return_bias = self.config.get("ReturnBias", False)

        if "AccelSigma" in self.config and "AccelCov" in self.config:
            raise ValueError(
                "Can't set both AccelSigma and AccelCov in IMUSensor, use one of them in your configuration"
            )

        if "AngVelSigma" in self.config and "AngVelCov" in self.config:
            raise ValueError(
                "Can't set both AngVelSigma and AngVelCov in IMUSensor, use one of them in your configuration"
            )

        if "AccelBiasSigma" in self.config and "AccelBiasCov" in self.config:
            raise ValueError(
                "Can't set both AccelBiasSigma and AccelBiasCov in IMUSensor, use one of them in your configuration"
            )

        if "AngVelBiasSigma" in self.config and "AngVelBiasCov" in self.config:
            raise ValueError(
                "Can't set both AngVelBiasSigma and AngVelBiasCov in IMUSensor, use one of them in your configuration"
            )

        self.shape = [4, 3] if return_bias else [2, 3]

        super(IMUSensor, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return self.shape


class LocationSensor(HoloOceanSensor):
    """Gets the location of the agent in the world.

    Returns coordinates in ``[x, y, z]`` format (see :ref:`coordinate-system`)

    **Configuration**

    The ``configuration`` block (see :ref:`configuration-block`) accepts the
    following options:

    - ``Sigma``/``Cov``: Covariance/Std. Can be scalar, 3-vector or 3x3-matrix. Set one or the other. Defaults to 0 => no noise.

    """

    sensor_type = "LocationSensor"

    def __init__(
        self, client, agent_name, agent_type, name="LocationSensor", config=None
    ):
        self.config = {} if config is None else config

        if "Sigma" in self.config and "Cov" in self.config:
            raise ValueError(
                "Can't set both Sigma and Cov in LocationSensor, use one of them in your configuration"
            )

        super(LocationSensor, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return [3]


class RotationSensor(HoloOceanSensor):
    """Gets the rotation of the agent in the world, with rotation XYZ about the fixed frame, in degrees.

    Returns ``[roll, pitch, yaw]`` (see :ref:`rotations`)
    """

    sensor_type = "RotationSensor"

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return [3]


class VelocitySensor(HoloOceanSensor):
    """Returns the x, y, and z velocity of the sensor in the global frame."""

    sensor_type = "VelocitySensor"

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return [3]


class DynamicsSensor(HoloOceanSensor):
    """Gives all relevant information needed for implementing custom dynamics. Returns are all in the global frame and are as follows:

       [acceleration, velocity, position, angular accel., angular velocity, rpy]

    all of which are 3-vectors and rpy is roll, pitch, and yaw. This is the ONLY sensor that by default
    doesn't operate in its socket, but rather in the COM. This is mostly for convenience since 99% of the
    time when doing custom dynamics the information is wanted at the COM.

    **Configuration**

    The ``configuration`` block (see :ref:`configuration-block`) accepts the
    following options:

    - ``UseCOM``: Whether to return data relative to the COM or the specified socket. Defaults to true.
    - ``UseRPY``: Whether to return orientation as roll, pitch, yaw, or as a quaternion. Defaults to true. When true, sensor returns an 18 vector, when false sensor returns as 19 vector. Quaternion is specified with scalar as last value ie x,y,z,w.
    """

    sensor_type = "DynamicsSensor"

    def __init__(
        self, client, agent_name, agent_type, name="DynamicsSensor", config=None
    ):
        self.config = {} if config is None else config

        use_rpy = self.config.get("UseRPY", True)

        self.shape = [18] if use_rpy else [19]

        super(DynamicsSensor, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return self.shape


class RangeFinderSensor(HoloOceanSensor):
    """Returns distances to nearest collisions in the directions specified by
    the parameters. If no hit is detected by the laser, a negative value is returned.

    **Configuration**

    The ``configuration`` block (see :ref:`configuration-block`) accepts the
    following options:

    - ``LaserMaxDistance``: Max Distance in meters of RangeFinder. (default 10)
    - ``LaserCount``: Number of lasers in sensor. Lasers are distributed evenly along the cone defined by laser angle. (default 1)
    - ``LaserAngle``: Angle of elevation of lasers from origin. Measured in degrees. Straight up would be 90 degrees, down would be -90. (default 0)
    - ``LaserDebug``: Show debug traces. (default false)
    """

    sensor_type = "RangeFinderSensor"

    def __init__(
        self,
        client,
        agent_name,
        agent_type,
        name="RangeFinderSensor",
        config=None,
    ):
        config = {} if config is None else config
        self.laser_count = config["LaserCount"] if "LaserCount" in config else 1

        super().__init__(client, agent_name, agent_type, name, config)

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return [self.laser_count]


######################### HOLODECK SENSORS WE DON'T USE ##############################
class DistanceTask(HoloOceanSensor):
    sensor_type = "DistanceTask"

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return [2]


class LocationTask(HoloOceanSensor):
    sensor_type = "LocationTask"

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return [2]


class FollowTask(HoloOceanSensor):
    sensor_type = "FollowTask"

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return [2]


class AvoidTask(HoloOceanSensor):
    sensor_type = "AvoidTask"

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return [2]


class CupGameTask(HoloOceanSensor):
    sensor_type = "CupGameTask"

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return [2]

    def start_game(self, num_shuffles, speed=3, seed=None):
        """Start the cup game and set its configuration. Do not call if the config file contains a cup task configuration
        block, as it will override the configuration and cause undefined behavior.

        Args:
            num_shuffles (:obj:`int`): Number of shuffles
            speed (:obj:`int`): Speed of the shuffle. Works best between 1-10
            seed (:obj:`int`): Seed to rotate the cups the same way every time. If none is given, a seed will not be used.
        """
        use_seed = seed is not None
        if seed is None:
            seed = 0  # have to pass a value
        config_command = CustomCommand(
            "CupGameConfig",
            num_params=[speed, num_shuffles, int(use_seed), seed],
        )
        start_command = CustomCommand("StartCupGame")
        self._client.command_center.enqueue_command(config_command)
        self._client.command_center.enqueue_command(start_command)


class CleanUpTask(HoloOceanSensor):
    sensor_type = "CleanUpTask"

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return [2]

    def start_task(self, num_trash, use_table=False):
        """Spawn trash around the trash can. Do not call if the config file contains a clean up task configuration
        block.

        Args:
            num_trash (:obj:`int`): Amount of trash to spawn
            use_table (:obj:`bool`, optional): If True a table will spawn next to the trash can, all trash will be on
                the table, and the trash can lid will be absent. This makes the task significantly easier. If False,
                all trash will spawn on the ground. Defaults to False.
        """

        if self.config is not None or self.config != {}:
            raise HoloOceanConfigurationException(
                "Called CleanUpTask start_task when configuration block already \
                specified. Must remove configuration block before calling."
            )

        config_command = CustomCommand(
            "CleanUpConfig", num_params=[num_trash, int(use_table)]
        )
        self._client.command_center.enqueue_command(config_command)


class JointRotationSensor(HoloOceanSensor):
    """Returns the state of the :class:`~holoocean.agents.AndroidAgent`'s or the
    :class:`~holoocean.agents.HandAgent`'s joints.

    """

    sensor_type = "JointRotationSensor"

    def __init__(self, client, agent_name, agent_type, name="RGBCamera", config=None):
        if holoocean.agents.AndroidAgent.agent_type in agent_type:
            # Should match AAndroid::TOTAL_DOF
            self.elements = 94
        elif agent_type == holoocean.agents.HandAgent.agent_type:
            # AHandAgent::TOTAL_JOINT_DOF
            self.elements = 23
        else:
            raise HoloOceanConfigurationException(
                "Attempting to use JointRotationSensor with unsupported"
                "agent type '{}'!".format(agent_type)
            )

        super(JointRotationSensor, self).__init__(
            client, agent_name, agent_type, name, config
        )

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return [self.elements]


class PressureSensor(HoloOceanSensor):
    """For each joint on the :class:`~holoocean.agents.AndroidAgent` or the
    :class:`~holoocean.agents.HandAgent`, returns the pressure on the
    joint.

    For each joint, returns ``[x_loc, y_loc, z_loc, force]``.

    """

    sensor_type = "PressureSensor"

    def __init__(self, client, agent_name, agent_type, name="RGBCamera", config=None):
        if holoocean.agents.AndroidAgent.agent_type in agent_type:
            # Should match AAndroid::NUM_JOINTS
            self.elements = 48
        elif agent_type == holoocean.agents.HandAgent.agent_type:
            # AHandAgent::NUM_JOINTS
            self.elements = 16
        else:
            raise HoloOceanConfigurationException(
                "Attempting to use PressureSensor with unsupported"
                "agent type '{}'!".format(agent_type)
            )

        super(PressureSensor, self).__init__(
            client, agent_name, agent_type, name, config
        )

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return [self.elements * (3 + 1)]


class RelativeSkeletalPositionSensor(HoloOceanSensor):
    """Gets the position of each bone in a skeletal mesh as a quaternion.

    Returns a numpy array with four entries for each bone.
    """

    def __init__(self, client, agent_name, agent_type, name="RGBCamera", config=None):
        if holoocean.agents.AndroidAgent.agent_type in agent_type:
            # Should match AAndroid::NumBones
            self.elements = 60
        elif agent_type == holoocean.agents.HandAgent.agent_type:
            # AHandAgent::NumBones
            self.elements = 17
        else:
            raise HoloOceanConfigurationException(
                "Attempting to use RelativeSkeletalPositionSensor with unsupported"
                "agent type {}!".format(agent_type)
            )
        super(RelativeSkeletalPositionSensor, self).__init__(
            client, agent_name, agent_type, name, config
        )

    sensor_type = "RelativeSkeletalPositionSensor"

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return [self.elements, 4]


class CollisionSensor(HoloOceanSensor):
    """Returns true if the agent is colliding with anything (including the ground)."""

    sensor_type = "CollisionSensor"

    @property
    def dtype(self):
        return np.bool_

    @property
    def data_shape(self):
        return [1]


class WorldNumSensor(HoloOceanSensor):
    """Returns any numeric value from the world corresponding to a given key. This is
    world specific.
    """

    sensor_type = "WorldNumSensor"

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return [1]


class BallLocationSensor(WorldNumSensor):
    """For the CupGame task, returns which cup the ball is underneath.

    The cups are numbered 0-2, from the agents perspective, left to right. As soon
    as a swap begins, the number returned by this sensor is updated to the balls new
    position after the swap ends.

    Only works in the CupGame world.

    """

    default_config = {"Key": "BallLocation"}

    @property
    def dtype(self):
        return np.int8


class AbuseSensor(HoloOceanSensor):
    """Returns True if the agent has been abused. Abuse is calculated differently for
    different agents. The Sphere and Hand agent cannot be abused. The Uav, Android,
    and Turtle agents can be abused by experiencing high levels of acceleration.
    The Uav is abused when its blades collide with another object, and the Turtle
    agent is abused when it's flipped over.

    **Configuration**

    - ``AccelerationLimit``: Maximum acceleration the agent can endure before
      being considered abused. The default depends on the agent, usually around 300 m/s^2.

    """

    sensor_type = "AbuseSensor"

    @property
    def dtype(self):
        return np.int8

    @property
    def data_shape(self):
        return [1]


class RGBCamera(HoloOceanSensor):
    """Captures agent's view.

    The default capture resolution is 256x256x256x4, corresponding to the RGBA channels.
    The resolution can be increased, but will significantly impact performance.

    **Configuration**

    The ``configuration`` block (see :ref:`configuration-block`) accepts the following
    options:

    - ``CaptureWidth``: Width of captured image
    - ``CaptureHeight``: Height of captured image

    """

    sensor_type = "RGBCamera"

    def __init__(self, client, agent_name, agent_type, name="RGBCamera", config=None):
        self.config = {} if config is None else config

        width = 256
        height = 256

        if "CaptureHeight" in self.config:
            height = self.config["CaptureHeight"]

        if "CaptureWidth" in self.config:
            width = self.config["CaptureWidth"]

        self.shape = (height, width, 4)

        super(RGBCamera, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )

    @property
    def dtype(self):
        return np.uint8

    @property
    def data_shape(self):
        return self.shape

    def set_ticks_per_capture(self, ticks_per_capture):
        """Sets this RGBCamera to capture a new frame every ticks_per_capture.

        The sensor's image will remain unchanged between captures.

        This method must be called after every call to env.reset.

        Args:
            ticks_per_capture (:obj:`int`): The amount of ticks to wait between camera captures.
        """
        if not isinstance(ticks_per_capture, int) or ticks_per_capture < 1:
            raise HoloOceanConfigurationException(
                "Invalid ticks_per_capture value " + str(ticks_per_capture)
            )

        command_to_send = RGBCameraRateCommand(
            self.agent_name, self.name, ticks_per_capture
        )
        self._client.command_center.enqueue_command(command_to_send)
        self.tick_every = ticks_per_capture


######################## HOLOOCEAN CUSTOM SENSORS ###########################
# Make sure to also add your new sensor to SensorDefinition below


class PoseSensor(HoloOceanSensor):
    """Gets the forward, right, and up vector for the agent.
    Note that this is based on the sensor's frame, not the agent's frame so in the IMU socket,
    it will be NED, and in COM socket it will NWU. Our provided configurations have the sensor in the IMU socket.

    Returns a 2D numpy array of

    ::

       [ [R, p],
         [0, 1] ]

    where R is the rotation matrix (See OrientationSensor) and p is the robot world location (see LocationSensor)
    """

    sensor_type = "PoseSensor"

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return [4, 4]


class SidescanSonar(HoloOceanSensor):
    """Simulates a sidescan sonar. See :ref:`configure-octree` for more on
    how to configure the octree that is used.

    **Configuration**

    The ``configuration`` block (see :ref:`configuration-block`) accepts any of
    the options in the following sections.

    **Basic Configuration**

    - ``Azimuth``: Azimuth (side to side) angle visible in degrees, defaults to 170.
    - ``Elevation``: Elevation angle (up and down) visible in degrees, defaults to 0.25.
    - ``RangeMin``: Minimum range visible in meters, defaults to 0.5.
    - ``RangeMax``: Maximum range visible in meters, defaults to 35.
    - ``RangeBins``/``RangeRes``: Number of range bins of resulting image, or resolution (length in meters) of each bin. Set one or the other. Defaults to 0.05 m.

    **Noise Configuration**

    - ``AddSigma``/``AddCov``: Additive noise std/covariance from a Rayleigh distribution. Needs to be a float. Set one or the other. Defaults to 0, or off.
    - ``MultSigma``/``MultCov``: Multiplication noise std/covariance from a normal distribution. Needs to be a float. Set one or the other. Defaults to 0, or off.

    **Advanced Configuration**

    - ``ShowWarning``: Whether to show on screen warning about sonar computation happening. Defaults to True.
    - ``AzimuthBins``/``AzimuthRes``: Number of azimuth bins of resulting image, or resolution (length in degrees) of each bin. Set one or the other. By default this is computed based on the OctreeMin.
    - ``ElevationBins``/``ElevationRes``: Number of elevation bins used when shadowing is done, or resolution (length in degrees) of each bin. Set one or the other. By default this is computed based on the octree size and the min range. Should only be set if shadowing isn't working.
    - ``InitOctreeRange``: Upon startup, all mid-level octrees within this distance of the agent will be created.
    - ``ViewRegion``: Turns on green lines to see visible region. Defaults to False.
    - ``ViewOctree``: What octree leaves to show. Less than -1 means none, -1 means all, and anything greater than or equal to 0 shows the corresponding beam index. Defaults to -10.
    - ``ShadowEpsilon``: What constitutes a break between clusters when shadowing. Defaults to 4*OctreeMin.
    - ``WaterDensity``: Density of water in kg/m^3. Defaults to 997.
    - ``WaterSpeedSound``: Speed of sound in water in m/s. Defaults to 1480.
    - ``UseApprox``: Whether to use the faster approximation of Atan2 or the slower exact implementation. Defaults to True.

    """

    sensor_type = "SidescanSonar"

    def __init__(
        self, client, agent_name, agent_type, name="SidescanSonar", config=None
    ):
        self.config = {} if config is None else config

        range_min = self.config.get("RangeMin", 0.5)
        range_max = self.config.get("RangeMax", 35)
        range_res = 0.05

        if "RangeBins" in self.config and "RangeRes" in self.config:
            raise ValueError(
                "Can't set both RangeBins and RangeRes in SidescanSonar, use one of them in your configuration"
            )
        elif "RangeBins" in self.config:
            range_bins = self.config["RangeBins"]
        elif "RangeRes" in self.config:
            range_bins = int((range_max - range_min) // self.config["RangeRes"])
        else:
            range_bins = int((range_max - range_min) // range_res)

        if "AzimuthBins" in self.config and "AzimuthRes" in self.config:
            raise ValueError(
                "Can't set both AzimuthBins and AzimuthRes in SidescanSonar, use one of them in your configuration"
            )

        if "ElevationBins" in self.config and "ElevationRes" in self.config:
            raise ValueError(
                "Can't set both ElevationBins and ElevationRes in SidescanSonar, use one of them in your configuration"
            )

        if "AddSigma" in self.config and "AddCov" in self.config:
            raise ValueError(
                "Can't set both AddSigma and AddCov in SidescanSonar, use one of them in your configuration"
            )

        if "MultSigma" in self.config and "MultCov" in self.config:
            raise ValueError(
                "Can't set both MultSigma and MultCov in SidescanSonar, use one of them in your configuration"
            )

        # Ensure shape of python variable matches what will be sent from the c++ side
        self.shape = [range_bins]

        super(SidescanSonar, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return self.shape


class ImagingSonar(HoloOceanSensor):
    """Simulates an imaging sonar. See :ref:`configure-octree` for more on
    how to configure the octree that is used.

    **Configuration**

    The ``configuration`` block (see :ref:`configuration-block`) accepts any of
    the options in the following sections.

    **Basic Configuration**

    - ``Azimuth``: Azimuth (side to side) angle visible in degrees, defaults to 120.
    - ``Elevation``: Elevation angle (up and down) visible in degrees, defaults to 20.
    - ``RangeMin``: Minimum range visible in meters, defaults to 0.1.
    - ``RangeMax``: Maximum range visible in meters, defaults to 10.
    - ``RangeBins``/``RangeRes``: Number of range bins of resulting image, or resolution (length in meters) of each bin. Set one or the other. Defaults to 512 bins.
    - ``AzimuthBins``/``AzimuthRes``: Number of azimuth bins of resulting image, or resolution (length in degrees) of each bin. Set one or the other. Defaults to 512 bins.

    **Noise Configuration**

    - ``AddSigma``/``AddCov``: Additive noise std/covariance from a Rayleigh distribution. Needs to be a float. Set one or the other. Defaults to 0, or off.
    - ``MultSigma``/``MultCov``: Multiplication noise std/covariance from a normal distribution. Needs to be a float. Set one or the other. Defaults to 0, or off.
    - ``MultiPath``: Whether to compute multipath or not. Defaults to False.
    - ``ClusterSize``: Size of cluster when multipath is enabled. Defaults to 5.
    - ``ScaleNoise``: Whether to scale the returned intensities or not. Defaults to False.
    - ``AzimuthStreaks``: What sort of azimuth artifacts to introduce. -1 is a removal artifact, 0 is no artifact, and 1 is increased gain artifact. Defaults to 0.
    - ``RangeSigma``: Additive noise std from an exponential distribution that will be added to the range measurements, and the intensities will be scaled by the pdf. Needs to be a float. Defaults to 0, or off.

    **Advanced Configuration**

    - ``ShowWarning``: Whether to show on screen warning about sonar computation happening. Defaults to True.
    - ``ElevationBins``/``ElevationRes``: Number of elevation bins used when shadowing is done, or resolution (length in degrees) of each bin. Set one or the other. By default this is computed based on the octree size and the min/max range. Should only be set if shadowing isn't working.
    - ``InitOctreeRange``: Upon startup, all mid-level octrees within this distance of the agent will be created.
    - ``ViewRegion``: Turns on green lines to see visible region. Defaults to False.
    - ``ViewOctree``: What octree leaves to show. Less than -1 means none, -1 means all, and anything greater than or equal to 0 shows the corresponding beam index. Defaults to -10.
    - ``ShadowEpsilon``: What constitutes a break between clusters when shadowing. Defaults to 4*OctreeMin.
    - ``WaterDensity``: Density of water in kg/m^3. Defaults to 997.
    - ``WaterSpeedSound``: Speed of sound in water in m/s. Defaults to 1480.
    - ``UseApprox``: Whether to use the faster approximation of Atan2 or the slower exact implementation. Defaults to True.

    """

    sensor_type = "ImagingSonar"

    def __init__(
        self, client, agent_name, agent_type, name="ImagingSonar", config=None
    ):
        self.config = {} if config is None else config

        b_range = 512
        b_azimuth = 512
        min_range = self.config.get("RangeMin", 0.1)
        max_range = self.config.get("RangeMax", 10)
        azimuth = self.config.get("Azimuth", 120)

        if "RangeBins" in self.config and "RangeRes" in self.config:
            raise ValueError(
                "Can't set both RangeBins and RangeRes in ImagingSonar, use one of them in your configuration"
            )
        elif "RangeBins" in self.config:
            b_range = self.config["RangeBins"]
        elif "RangeRes" in self.config:
            b_range = int((max_range - min_range) // self.config["RangeRes"])

        if "AzimuthBins" in self.config and "AzimuthRes" in self.config:
            raise ValueError(
                "Can't set both AzimuthBins and AzimuthRes in ImagingSonar, use one of them in your configuration"
            )
        elif "AzimuthBins" in self.config:
            b_azimuth = self.config["AzimuthBins"]
        elif "AzimuthRes" in self.config:
            b_azimuth = int(azimuth // self.config["AzimuthRes"])

        if "ElevationBins" in self.config and "ElevationRes" in self.config:
            raise ValueError(
                "Can't set both ElevationBins and ElevationRes in ImagingSonar, use one of them in your configuration"
            )

        if "AddSigma" in self.config and "AddCov" in self.config:
            raise ValueError(
                "Can't set both AddSigma and AddCov in ImagingSonar, use one of them in your configuration"
            )

        if "MultSigma" in self.config and "MultCov" in self.config:
            raise ValueError(
                "Can't set both MultSigma and MultCov in ImagingSonar, use one of them in your configuration"
            )

        self.shape = (b_range, b_azimuth)

        super(ImagingSonar, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return self.shape


class SinglebeamSonar(HoloOceanSensor):
    """Simulates an echosounder, which is a sonar sensor with a single cone shaped beam. See :ref:`configure-octree` for more on
    how to configure the octree that is used.

    Returns a 1D numpy array of the average intensities held in each range bin of the sensor. The length of the array is specified by the number of range bins chosen for the sensor.

    **Configuration**

    The ``configuration`` block (see :ref:`configuration-block`) accepts any of
    the options in the following sections.

    **Basic Configuration**

    - ``OpeningAngle``: Opening angle of the cone visible in degrees, defaults to 30. In this documentation, the opening angle would be 2 times the semi-vertical angle of the cone.
    - ``RangeMin``: Minimum range visible in meters, defaults to 0.5.
    - ``RangeMax``: Maximum range visible in meters, defaults to 10.
    - ``RangeBins``/``RangeRes``: Number of range bins of resulting image, or resolution (length in meters) of each bin. Set one or the other. Defaults to 200 bins.

    **Noise Configuration**

    - ``AddSigma``/``AddCov``: Additive noise std/covariance from a Rayleigh distribution. Needs to be a float. Set one or the other. Defaults to 0, or off.
    - ``MultSigma``/``MultCov``: Multiplication noise std/covariance from a normal distribution. Needs to be a float. Set one or the other. Defaults to 0, or off.
    - ``RangeSigma``: Additive noise std from an exponential distribution that will be added to the range measurements. Needs to be a float. Defaults to 0/off.

    **Advanced Configuration**

    - ``ShowWarning``: Whether to show on screen warning about sonar computation happening. Defaults to True.
    - ``OpeningAngleBins``/``OpeningAngleRes``: Number of OpeningAngle bins used when shadowing is done, or resolution (length in degrees) of each bin. Set one or the other. By default this is computed based on the octree size and the min/max range. Should only be set if shadowing isn't working.
    - ``CentralAngleBins``/``CentralAngleRes``: Number of CentralAngle bins used when shadowing is done, or resolution (length in degrees) of each bin. Set one or the other. By default this is computed based on the octree size and the min/max range. Should only be set if shadowing isn't working.
    - ``InitOctreeRange``: Upon startup, all mid-level octrees within this distance of the agent will be created.
    - ``ViewRegion``: Turns on green lines to see visible region. Defaults to False.
    - ``ViewOctree``: What octree leaves to show. Less than -1 means none, -1 means all, and anything greater than or equal to 0 shows the corresponding beam index. Defaults to -10.
    - ``ShadowEpsilon``: What constitutes a break between clusters when shadowing. Defaults to 4*OctreeMin.
    - ``WaterDensity``: Density of water in kg/m^3. Defaults to 997.
    - ``WaterSpeedSound``: Speed of sound in water in m/s. Defaults to 1480.
    - ``UseApprox``: Whether to use the faster approximation of Atan2 or the slower exact implementation. Defaults to True.
    """

    sensor_type = "SinglebeamSonar"

    def __init__(
        self,
        client,
        agent_name,
        agent_type,
        name="SinglebeamSonar",
        config=None,
    ):
        self.config = {} if config is None else config

        # default range for bins
        b_range = 200
        min_range = self.config.get("RangeMin", 0.5)
        max_range = self.config.get("RangeMax", 10)

        if "RangeBins" in self.config and "RangeRes" in self.config:
            raise ValueError(
                "Can't set both RangeBins and RangeRes in SinglebeamSonar, use one of them in your configuration"
            )
        elif "RangeBins" in self.config:
            b_range = self.config["RangeBins"]
        elif "RangeRes" in self.config:
            b_range = int((max_range - min_range) // self.config["RangeRes"])

        if "OpeningAngleBins" in self.config and "OpeningAngleRes" in self.config:
            raise ValueError(
                "Can't set both OpeningAngleBins and OpeningAngleRes in SinglebeamSonar, use one of them in your configuration"
            )

        if "CentralAngleBins" in self.config and "CentralAngleRes" in self.config:
            raise ValueError(
                "Can't set both CentralAngleBins and CentralAngleRes in SinglebeamSonar, use one of them in your configuration"
            )

        if "AddSigma" in self.config and "AddCov" in self.config:
            raise ValueError(
                "Can't set both AddSigma and AddCov in SinglebeamSonar, use one of them in your configuration"
            )

        if "MultSigma" in self.config and "MultCov" in self.config:
            raise ValueError(
                "Can't set both MultSigma and MultCov in SinglebeamSonar, use one of them in your configuration"
            )

        self.shape = [b_range]

        super(SinglebeamSonar, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return self.shape


class RaycastSinglebeamSonar(HoloOceanSensor):
    """Simulates an echosounder, which is a sonar sensor with a single cone shaped beam.

    Returns a 1D numpy array of the average intensities held in each range bin of the sensor. The length of the array is specified by the number of range bins chosen for the sensor.

    **Configuration**

    The ``configuration`` block (see :ref:`configuration-block`) accepts any of
    the options in the following sections.

    **Basic Configuration**

    - ``OpeningAngle``: Opening angle of the cone visible in degrees, defaults to 30. In this documentation, the opening angle would be 2 times the semi-vertical angle of the cone.
    - ``RangeMin``: Minimum range visible in meters, defaults to 0.5.
    - ``RangeMax``: Maximum range visible in meters, defaults to 10.
    - ``RangeBins``/``RangeRes``: Number of range bins of resulting image, or resolution (length in meters) of each bin. Set one or the other. Defaults to 200 bins.

    **Noise Configuration**

    - ``AddSigma``/``AddCov``: Additive noise std/covariance from a Rayleigh distribution. Needs to be a float. Set one or the other. Defaults to 0, or off.
    - ``MultSigma``/``MultCov``: Multiplication noise std/covariance from a normal distribution. Needs to be a float. Set one or the other. Defaults to 0, or off.
    - ``RangeSigma``: Additive noise std from an exponential distribution that will be added to the range measurements. Needs to be a float. Defaults to 0/off.

    **Advanced Configuration**

    - ``OpeningAngleRes``/`OpeningAngleRays``: The resolution or raycount of the opening angle, the resolution coming out from the center. Set one or the other. Defaults to solving resolution equations based off your parameters.
    - ``CentralAngleRes``/``CentralAngleRays``/``CentralAngleEuclidian``: The resolution, ray count, or euclidian sized gap of the central angle, the resolution going around the center. Set one or the options. Defaults to solving resolution equations based off your parameters.
    - ``ViewRegion``: Turns on green lines to see visible region. Defaults to False.
    - ``ViewRays``: Turns in green lines to see rays. Defaults to False.
    - ``ViewPoints``: Turns on red points to see hit points on objects. Defaults to False.
    - ``WaterDensity``: Density of water in kg/m^3. Defaults to 997.
    - ``WaterSpeedSound``: Speed of sound in water in m/s. Defaults to 1480.
    - ``IgnorePlants``: Whether or not the sonar will ignore plants. Defaults to False.
    """

    sensor_type = "RaycastSinglebeamSonar"

    def __init__(
        self,
        client,
        agent_name,
        agent_type,
        name="RaycastSinglebeamSonar",
        config=None,
    ):
        self.config = (
            {} if config is None else config
        )  # ensure an empty dictionary exists if no config is given

        ## Error handling

        if "RangeBins" in self.config and "RangeRes" in self.config:
            raise ValueError(
                "Can't set both RangeBins and RangeRes in RaycastSinglebeamSonar, use one of them in your configuration"
            )
        if "AddSigma" in self.config and "AddCov" in self.config:
            raise ValueError(
                "Can't set both AddSigma and AddCov in RaycastSinglebeamSonar, use one of them in your configuration"
            )
        if "MultSigma" in self.config and "MultCov" in self.config:
            raise ValueError(
                "Can't set both MultSigma and MultCov in RaycastSinglebeamSonar, use one of them in your configuration"
            )
        if "OpeningAngle" in self.config and "Elevation" in self.config:
            raise ValueError(
                "Can't set both OpeningAngle and Elevation in RaycastSinglebeamSonar, use one of them in your configuration"
            )
        if "OpeningAngleRes" in self.config and "OpeningAngleRays" in self.config:
            raise ValueError(
                "Can't set both OpeningAngleRes and OpeningAngleRays in RaycastSinglebeamSonar, use one of them in your configuration"
            )
        central_angle_choices = [
            "CentralAngleRes",
            "CentralAngleRays",
            "CentralAngleEuclidian",
        ]
        chosen_central_angles = [i for i in central_angle_choices if i in self.config]
        if len(chosen_central_angles) > 1:
            raise ValueError(
                f"Can't set more than one of {central_angle_choices} in RaycastSinglebeamSonar, use one of them in your configuration"
            )

        # Set all default values (this will ignore / retrieve any values that the user set)

        # Basic config
        min_range = self.config.setdefault("RangeMin", 0.5)
        max_range = self.config.setdefault("RangeMax", 10)
        if "OpeningAngle" in self.config:
            self.config.setdefault("Elevation", self.config["OpeningAngle"] / 2)
        elif "Elevation" in self.config:
            self.config.setdefault("Elevation", self.config["Elevation"])
        else:
            self.config.setdefault("Elevation", 15)  # half of default OpeningAngle 30
        self.config.setdefault("Azimuth", 360)
        if "RangeRes" not in self.config:
            range_bins = self.config.setdefault("RangeBins", 200)
            range_res = (max_range - min_range) / range_bins
            self.config.setdefault("RangeRes", range_res)
        else:
            range_bins = int((max_range - min_range) // self.config["RangeRes"])
            range_bins_updated = self.config.setdefault("RangeBins", range_bins)
            range_res = (max_range - min_range) / range_bins_updated
            self.config.setdefault("RangeRes", range_res)

        # Noise config
        if "AddCov" not in self.config:
            self.config.setdefault("AddSigma", 0)
        if "MultCov" not in self.config:
            self.config.setdefault("MultSigma", 0)
        self.config.setdefault("RangeSigma", 0)

        # Advanced config
        self.config.setdefault("ViewRegion", False)
        self.config.setdefault("ViewRays", False)
        self.config.setdefault("ViewPoints", False)
        self.config.setdefault("WaterDensity", 997)
        self.config.setdefault("WaterSpeedSound", 1480)
        elev = self.config["Elevation"]
        range_res = self.config["RangeRes"]
        if ("OpeningAngleRes") in self.config:
            self.config.setdefault("OpeningAngleRes", self.config["OpeningAngleRes"])
        elif ("OpeningAngleRays") in self.config:
            # Don't have to multiply elevation by 2, assuming that the user put the raycount from the equation in docs for singlebeam which adds a /2.
            opening_res = (elev) / self.config["OpeningAngleRays"]
            self.config.setdefault("OpeningAngleRes", opening_res)
            print(
                "Singlebeam sonar calculated opening angle resolution",
                opening_res,
            )
        else:
            frac = max_range / (max_range - range_res)
            opening_angle_res = (
                elev - np.rad2deg(np.arccos(frac * np.cos(np.deg2rad(elev))))
            ) / 2
            self.config.setdefault("OpeningAngleRes", opening_angle_res)
            print(
                "Singlebeam sonar calculated opening angle resolution",
                opening_angle_res,
            )

        if ("CentralAngleRes") in self.config:
            self.config.setdefault("CentralAngleRes", self.config["CentralAngleRes"])
        elif ("CentralAngleRays") in self.config:
            central_res = 360 / self.config["CentralAngleRays"]
            self.config.setdefault("CentralAngleRes", central_res)
            print("Singlebeam sonar calculated central resolution:", central_res)
        elif ("CentralAngleEuclidian") in self.config:
            euc_dist = self.config["CentralAngleEuclidian"]
            central_res = euc_dist / (max_range * np.sin(elev))
            self.config.setdefault("CentralAngleRes", central_res)
            print("Singlebeam sonar calculated central resolution:", central_res)
        else:
            # default to 10 cm between rays at max range, runs at 60 fps, no noticible visual difference from 1cm at 30 meters range
            euc_dist = 10
            central_res = euc_dist / (max_range * np.sin(np.deg2rad(elev)))
            self.config.setdefault("CentralAngleRes", central_res)
            print("Singlebeam sonar calculated central resolution:", central_res)

        self.shape = [range_bins]

        super(RaycastSinglebeamSonar, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return self.shape


class SemanticRaycastSinglebeamSonar(HoloOceanSensor):
    """
    WORK IN PROGRESS

    Simulates an echosounder, which is a sonar sensor with a single cone shaped beam.

    Returns a 2D numpy array of the where each row is a range bin, and within the columns is:
    if using tags: [overall intensity, 1st category, 1st intensity, 2nd category, 2nd intensity]
    if using ids: [overall intensity, 1st category, 1st id, 1st intensity, 2nd category, 2nd id, 2nd intensity]
    Can be set to return just the category, or the category and the instance id.
    The length of the array is specified by the number of range bins chosen for the sensor, and by whether its returning category or category and Ids.

    **Configuration**

    The ``configuration`` block (see :ref:`configuration-block`) accepts any of
    the options in the following sections.

    **Basic Configuration**

    - ``OpeningAngle``: Opening angle of the cone visible in degrees, defaults to 30. In this documentation, the opening angle would be 2 times the semi-vertical angle of the cone.
    - ``RangeMin``: Minimum range visible in meters, defaults to 0.5.
    - ``RangeMax``: Maximum range visible in meters, defaults to 10.
    - ``RangeBins``/``RangeRes``: Number of range bins of resulting image, or resolution (length in meters) of each bin. Set one or the other. Defaults to 200 bins.
    - ``UseIds``: Whether to return the instance id of the objects hit. Defaults to False.
    - ``UseTags``: Whether to return the category of the objects hit. Defaults to True. Only one of UseIds or UseTags can be set to True, and if neither is, will default to UseTags.

    **Noise Configuration**

    - ``AddSigma``/``AddCov``: Additive noise std/covariance from a Rayleigh distribution. Needs to be a float. Set one or the other. Defaults to 0, or off.
    - ``MultSigma``/``MultCov``: Multiplication noise std/covariance from a normal distribution. Needs to be a float. Set one or the other. Defaults to 0, or off.
    - ``RangeSigma``: Additive noise std from an exponential distribution that will be added to the range measurements. Needs to be a float. Defaults to 0/off.

    **Advanced Configuration**

    - ``ViewRegion``: Turns on green lines to see visible region. Defaults to False.
    - ``ViewRays``: Turns in green lines to see rays. Defaults to False.
    - ``ViewPoints``: Turns on red points to see hit points on objects. Defaults to False.
    - ``WaterDensity``: Density of water in kg/m^3. Defaults to 997.
    - ``WaterSpeedSound``: Speed of sound in water in m/s. Defaults to 1480.
    - ``IgnorePlants``: Whether or not the sonar will ignore plants. Defaults to False.
    """

    sensor_type = "SemanticRaycastSinglebeamSonar"

    def __init__(
        self,
        client,
        agent_name,
        agent_type,
        name="RaycastSinglebeamSonar",
        config=None,
    ):
        self.config = {} if config is None else config

        b_range = 200

        min_range = self.config.setdefault("RangeMin", 0.5)
        max_range = self.config.setdefault("RangeMax", 10)

        if "RangeBins" in self.config and "RangeRes" in self.config:
            raise ValueError(
                "Can't set both RangeBins and RangeRes in RaycastSinglebeamSonar, use one of them in your configuration"
            )
        elif "RangeBins" in self.config:
            b_range = self.config["RangeBins"]
        elif "RangeRes" in self.config:
            b_range = int((max_range - min_range) // self.config["RangeRes"])
            self.config["RangeBins"] = b_range

        if "AddSigma" in self.config and "AddCov" in self.config:
            raise ValueError(
                "Can't set both AddSigma and AddCov in RaycastSinglebeamSonar, use one of them in your configuration"
            )

        if "MultSigma" in self.config and "MultCov" in self.config:
            raise ValueError(
                "Can't set both MultSigma and MultCov in RaycastSinglebeamSonar, use one of them in your configuration"
            )

        if "OpeningAngle" in self.config and "Elevation" in self.config:
            raise ValueError(
                "Can't set both OpeningAngle and Elevation in RaycastSinglebeamSonar, use one of them in your configuration"
            )
        if "OpeningAngle" in self.config:
            self.config["Elevation"] = self.config["OpeningAngle"] / 2

        self.config["Azimuth"] = 360
        if "ViewPoints" not in self.config:
            self.config["ViewPoints"] = False
        if "ViewRays" not in self.config:
            self.config["ViewRays"] = False
        if "ViewRegion" not in self.config:
            self.config["ViewRegion"] = False
        if "WaterDensity" not in self.config:
            self.config["WaterDensity"] = 997
        if "WaterSpeedSound" not in self.config:
            self.config["WaterSpeedSound"] = 1480

        self.use_ids = self.config.get("UseIds", False)
        self.use_tags = self.config.get("UseTags", True)

        self.use_top_n = 2

        if self.use_ids:
            self.shape = [b_range, 1 + self.use_top_n * 3]
        elif self.use_tags:
            self.shape = [b_range, 1 + self.use_top_n * 2]
        else:
            raise ValueError(
                "Either UseIds or UseTags must be set to True in RaycastSinglebeamSonar, use one of them in your configuration"
            )

        super(SemanticRaycastSinglebeamSonar, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return self.shape


class RaycastSidescanSonar(HoloOceanSensor):
    """Simulates a sidescan sonar.

    The ``configuration`` block (see :ref:`configuration-block`) accepts any of
    the options in the following sections.

    **Basic Configuration**

    - ``RangeMin``: Minimum range visible in meters, defaults to 0.5.
    - ``RangeMax``: Maximum range visible in meters, defaults to 35.
    - ``Azimuth``: Azimuth (side to side) angle visible in degrees, defaults to 170.
    - ``Elevation``: Elevation angle (up and down) visible in degrees, defaults to 0.25.
    - ``RangeBins``/``RangeRes``: Number of range bins of resulting image, or resolution (length in meters) of each bin. Set one or the other. Defaults to 0.05 m range resolution.

    **Noise Configuration**

    - ``AddSigma``/``AddCov``: Additive noise std/covariance from a Rayleigh distribution. Needs to be a float. Set one or the other. Defaults to 0, or off.
    - ``MultSigma``/``MultCov``: Multiplication noise std/covariance from a normal distribution. Needs to be a float. Set one or the other. Defaults to 0, or off.

    **Advanced Configuration**

    - ``AzimuthRayCount``/``AzimuthRayRes``: Setting these is usually unnecessary. The default is determined based off of the other sensor parameters. If you do set these, only set one of the two options. The number of rays used in the azimuth, or the resolution for tha ray spacing across the azimuth.
    - ``ElevationRayCount``/``ElevationRayRes``: Setting these is usually unnecessary. The default is determined based off of the other sensor parameters. If you do set these, only set one of the two options. The number of rays used in the elevation, or the resolution for tha ray spacing across the elevation.
    - ``ViewRegion``: Turns on green lines to see visible region. Defaults to False.
    - ``ViewRays``: Turns in green lines to see rays. Defaults to False.
    - ``ViewPoints``: Turns on red points to see hit points on objects. Defaults to False.
    - ``WaterDensity``: Density of water in kg/m^3. Defaults to 997.
    - ``WaterSpeedSound``: Speed of sound in water in m/s. Defaults to 1480.
    - ``IgnorePlants``: Whether or not the sonar will ignore plants. Defaults to False.
    """

    sensor_type = "RaycastSidescanSonar"

    def __init__(
        self,
        client,
        agent_name,
        agent_type,
        name="RaycastSidescanSonar",
        config=None,
    ):
        self.config = (
            {} if config is None else config
        )  # ensure an empty dictionary exists if no config is given

        ## Error handling

        if "RangeBins" in self.config and "RangeRes" in self.config:
            raise ValueError(
                "Can't set both RangeBins and RangeRes in RaycastSidescanSonar, use one or the other in your configuration"
            )
        if "AddSigma" in self.config and "AddCov" in self.config:
            raise ValueError(
                "Can't set both AddSigma and AddCov in RaycastSidescanSonar, use one or the other in your configuration"
            )
        if "MultSigma" in self.config and "MultCov" in self.config:
            raise ValueError(
                "Can't set both MultSigma and MultCov in RaycastSidescanSonar, use one or the other in your configuration"
            )
        if "AzimuthRayCount" in self.config and "AzimuthRayRes" in self.config:
            raise ValueError(
                "Can't set both AzimuthRayCount and AzimuthRayRes in RaycastSidescanSonar, use one or the other in your configuration"
            )
        if "ElevationRayCount" in self.config and "ElevationRayRes" in self.config:
            raise ValueError(
                "Can't set both ElevationRayCount and ElevationRayRes in RaycastSidescanSonar, use one or the other in your configuration"
            )

        ## Set all default values (any values that the user set will take precedence over the defaults)

        # Basic Config
        min_range = self.config.setdefault("RangeMin", 0.5)
        max_range = self.config.setdefault("RangeMax", 35)
        azim_aperture = self.config.setdefault("Azimuth", 170)
        elev_aperture = self.config.setdefault("Elevation", 0.25)
        if (
            "RangeBins" not in self.config
        ):  # User sets one and the other is calculated, but both are used by the engine
            range_res = self.config.setdefault("RangeRes", 0.05)
            range_bins = int(
                np.ceil((max_range - min_range) / range_res)
            )  # Becuase of how a boost histogram works (which is what is used for the range data, we DO NOT add 1 here, this will get the correct number of bins for the range data)
            self.config["RangeBins"] = range_bins
            # The resolution that was passed in may not evenly divide the range, so we determine the closest resolution (ensuring that the new resolution <= user input) and update the config
            range_res = (max_range - min_range) / range_bins
            self.config["RangeRes"] = range_res
        else:
            range_bins = self.config.get("RangeBins")
            range_res = (
                (max_range - min_range) / range_bins
            )  # Because of boost bistograms and how they function, which we use for the range, there is no modifying by 1, all is well with this math
            self.config["RangeRes"] = range_res
        # Noise Config
        if "AddCov" not in self.config:
            _ = self.config.setdefault("AddSigma", 0)
        if "MultCov" not in self.config:
            _ = self.config.setdefault("MultSigma", 0)
        # Advanced Config
        if "AzimuthRayRes" not in self.config:
            # For the defaults here we are trying to ensure that every range bin will have at least one ray, ideally two, using the geometry of a sonar that is facing directly down towards a flat seafloor
            azim_rayres = (azim_aperture / 2) - np.rad2deg(
                np.arccos(
                    (max_range * np.cos(np.deg2rad(azim_aperture / 2)))
                    / (max_range - (range_res / 2))
                )
            )
            azim_raycount = int(np.ceil(azim_aperture / azim_rayres)) + 1
            azim_raycount = self.config.setdefault("AzimuthRayCount", azim_raycount)
            # The ray resolution may need to be updated afterwards, so recalculate to ensure it's accurate
            azim_rayres = azim_aperture / (azim_raycount - 1)
            self.config["AzimuthRayRes"] = azim_rayres
            # NOTE: An alternative to this computation would be to use the arc length formula and use that to approximate the azimuth ray resolution given the desired range resolution, but it results in many more rays than this approach, and I believe that this approach should be sufficient
        else:
            azim_raycount = (
                int(np.ceil(azim_aperture / self.config["AzimuthRayRes"])) + 1
            )  # Add 1 to account for including the limits as rays (0 and azim_aperture)
            self.config["AzimuthRayCount"] = azim_raycount
            # The resolution that was passed in may not evenly divide the aperture, so we determine the closest resolution (ensuring that the new resolution <= user input) and update the config
            azim_rayres = (
                azim_aperture / (azim_raycount - 1)
            )  # Subtract the 1 previously added to ensure spacing is reported accurately between rays, as the limits are included (0 and azim_aperture)
            self.config["AzimuthRayRes"] = azim_rayres
        if "ElevationRayRes" not in self.config:
            # For this we assume we want a worst case resolution (in meters) at the max range of a specified value (which follows below), from there we calculate how many rays that will result in, and the resolution that corresponds with that number of rays
            worst_case_elev_res = 0.1  # 10 cm
            elev_raycount = (
                int(
                    np.ceil(
                        elev_aperture
                        / np.rad2deg(np.arcsin(worst_case_elev_res / max_range))
                    )
                )
                + 1
            )  # Add 1 to ensure proper spacing with the resolution where the first ray is at 0 and the last at elev_aperture
            elev_raycount = self.config.setdefault("ElevationRayCount", elev_raycount)
            if elev_raycount == 1:
                elev_rayres = elev_aperture
            else:
                elev_rayres = (
                    elev_aperture / (elev_raycount - 1)
                )  # Subtract one to get proper spacing when we want first ray at 0, and last ray at elev_aperture (using a function like np.linspace)
            self.config["ElevationRayRes"] = elev_rayres
        else:
            elev_raycount = (
                int(np.ceil(elev_aperture / self.config["ElevationRayRes"])) + 1
            )  # Add 1 to account for including the limits as rays (0 and elev_aperture)
            self.config["ElevationRayCount"] = elev_raycount
            # The resolution that was passed in may not evenly divide the aperture, so we determine the closest resolution (ensuring that the new resolution <= user input) and update the config
            elev_rayres = (
                elev_aperture / (elev_raycount - 1)
            )  # Subtract the 1 previously added to ensure spacing is reported accurately between rays, as the limits are included (0 and elev_aperture)
            self.config["ElevationRayRes"] = elev_rayres
        _ = self.config.setdefault("ViewRegion", False)
        _ = self.config.setdefault("ViewRays", False)
        _ = self.config.setdefault("ViewPoints", False)
        _ = self.config.setdefault("WaterDensity", 997)
        _ = self.config.setdefault("WaterSpeedSound", 1480)

        print("Azimuth Rays", azim_raycount)
        print("Elevation Rays", elev_raycount)
        # TODO: Check for invalid numbers for all inputs (like some things cant be < 0, or even <= 0, or they may have limitations becuase of other parameters (rayresolution can't exceed aperture) and so on)

        # Set the shape for the range array (range_bins*2 because we have the port and starboard sides -- in this simuation we use one sensor, but usually for sidescan there are two, one mounted to the port side and the other to the starboard)
        self.shape = [
            range_bins
        ]  # [range_bins*2] was what it was set to before when 1 sensor was both lobes.

        super(RaycastSidescanSonar, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return self.shape


class GPUSidescanSonar(HoloOceanSensor):
    """Simulates a sidescan sonar. Utilizes the rendering pipeline for gpu acceleration.

    The ``configuration`` block (see :ref:`configuration-block`) accepts any of
    the options in the following sections.

    **Basic Configuration**

    - ``Azimuth``: Azimuth (side to side) angle visible in degrees, defaults to 85.
    - ``Elevation``: Elevation angle (up and down) visible in degrees, defaults to 0.25.
    - ``RangeMin``: Minimum range visible in meters, defaults to 0.5.
    - ``RangeMax``: Maximum range visible in meters, defaults to 35.
    - ``RangeBins``/``RangeRes``: Number of range bins of resulting image, or resolution (length in meters) of each bin. Set one or the other. Defaults to 0.05 m.

    **Noise Configuration**

    - ``AddSigma``/``AddCov``: Additive noise std/covariance from a Rayleigh distribution. Needs to be a float. Set one or the other. Defaults to 0, or off.
    - ``MultSigma``/``MultCov``: Multiplication noise std/covariance from a normal distribution. Needs to be a float. Set one or the other. Defaults to 0, or off.

    **Advanced Configuration**

    - ``ResolutionX``: Resolution of GPU sonar, usually a value between 8000 - 15000.
    - ``ViewRegion``: Turns on green lines to see visible region. Defaults to False.
    - ``WaterDensity``: Density of water in kg/m^3. Defaults to 997.
    - ``WaterSpeedSound``: Speed of sound in water in m/s. Defaults to 1480.
    - ``IgnorePlants``: Whether or not the sonar will ignore plants. Defaults to False.

    **Startup warm-up**: unlike raycast-based sensors, a GPU sonar's first reading or two after
    being added (via the initial scenario or a runtime ``add_sensors()``) may come back as zeros
    rather than real data, while its GPU render/readback pipeline catches up. This isn't garbage
    data or an error -- it's a genuine one-or-two-tick latency (observed: ~2 ticks for this sensor
    at ``Hz=10``/``ticks_per_sec=30``), not something an application can assume away. If your code
    ticks once right after adding this sensor and expects a populated reading immediately, expect
    to see zeros for the first tick or two instead; discard them or wait for the first non-zero
    read before treating the data as real. The exact tick count isn't a stable contract -- it has
    already shifted once (a hard-GPU-fence fix removed an existing readback race, at the cost of a
    one-tick-longer warm-up) and may shift again with future engine changes.
    """

    sensor_type = "GPUSidescanSonar"

    def __init__(
        self,
        client,
        agent_name,
        agent_type,
        name="GPUSidescanSonar",
        config=None,
    ):
        self.config = {} if config is None else config

        b_range = 200

        if "BinsRange" in self.config:
            b_range = self.config["BinsRange"]

        min_range = self.config.get("RangeMin", 0.5)
        max_range = self.config.get("RangeMax", 35)

        if "RangeBins" in self.config and "RangeRes" in self.config:
            raise ValueError(
                "Can't set both RangeBins and RangeRes in GPUSidescanSonar, use one of them in your configuration"
            )
        elif "RangeBins" in self.config:
            b_range = self.config["RangeBins"]
        elif "RangeRes" in self.config:
            b_range = int((max_range - min_range) // self.config["RangeRes"])

        if "AddSigma" in self.config and "AddCov" in self.config:
            raise ValueError(
                "Can't set both AddSigma and AddCov in GPUSidescanSonar, use one of them in your configuration"
            )

        if "MultSigma" in self.config and "MultCov" in self.config:
            raise ValueError(
                "Can't set both MultSigma and MultCov in GPUSidescanSonar, use one of them in your configuration"
            )

        self.shape = [b_range]

        super(GPUSidescanSonar, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return self.shape


class GPUSinglebeamSonar(HoloOceanSensor):
    """Simulates an echosounder, which is a sonar sensor with a single cone shaped beam.

    Returns a 1D numpy array of the average intensities held in each range bin of the sensor. The length of the array is specified by the number of range bins chosen for the sensor.

    **Configuration**

    The ``configuration`` block (see :ref:`configuration-block`) accepts the following
    options:

    The ``configuration`` block (see :ref:`configuration-block`) accepts any of
    the options in the following sections.

    **Basic Configuration**

    - ``OpeningAngle``: Opening angle of the cone visible in degrees, defaults to 30. In this documentation, the opening angle would be 2 times the semi-vertical angle of the cone.
    - ``RangeMin``: Minimum range visible in meters, defaults to 0.5.
    - ``RangeMax``: Maximum range visible in meters, defaults to 10.
    - ``RangeBins``/``RangeRes``: Number of range bins of resulting image, or resolution (length in meters) of each bin. Set one or the other. Defaults to 200 bins.

    **Noise Configuration**

    - ``AddSigma``/``AddCov``: Additive noise std/covariance from a Rayleigh distribution. Needs to be a float. Set one or the other. Defaults to 0, or off.
    - ``MultSigma``/``MultCov``: Multiplication noise std/covariance from a normal distribution. Needs to be a float. Set one or the other. Defaults to 0, or off.
    - ``RangeSigma``: Additive noise std from an exponential distribution that will be added to the range measurements. Needs to be a float. Defaults to 0/off.

    **Advanced Configuration**

    - ``ResolutionX``: Resolution of GPU sonar, usually a value between 1000 - 5000.
    - ``ViewRegion``: Turns on green lines to see visible region. Defaults to False.
    - ``ViewRays``: Turns in green lines to see rays. Defaults to False.
    - ``ViewPoints``: Turns on red points to see hit points on objects. Defaults to False.
    - ``WaterDensity``: Density of water in kg/m^3. Defaults to 997.
    - ``WaterSpeedSound``: Speed of sound in water in m/s. Defaults to 1480.
    - ``IgnorePlants``: Whether or not the sonar will ignore plants. Defaults to False.
    """

    sensor_type = "GPUSinglebeamSonar"

    def __init__(
        self,
        client,
        agent_name,
        agent_type,
        name="GPUSinglebeamSonar",
        config=None,
    ):
        self.config = {} if config is None else config

        # default range for bins
        b_range = 200
        min_range = self.config.get("RangeMin", 0.5)
        max_range = self.config.get("RangeMax", 10)

        if "RangeBins" in self.config and "RangeRes" in self.config:
            raise ValueError(
                "Can't set both RangeBins and RangeRes in GPUSinglebeamSonar, use one of them in your configuration"
            )
        elif "RangeBins" in self.config:
            b_range = self.config["RangeBins"]
        elif "RangeRes" in self.config:
            b_range = int((max_range - min_range) // self.config["RangeRes"])

        if "OpeningAngleBins" in self.config and "OpeningAngleRes" in self.config:
            raise ValueError(
                "Can't set both OpeningAngleBins and OpeningAngleRes in GPUSinglebeamSonar, use one of them in your configuration"
            )

        if "CentralAngleBins" in self.config and "CentralAngleRes" in self.config:
            raise ValueError(
                "Can't set both CentralAngleBins and CentralAngleRes in GPUSinglebeamSonar, use one of them in your configuration"
            )

        if "AddSigma" in self.config and "AddCov" in self.config:
            raise ValueError(
                "Can't set both AddSigma and AddCov in GPUSinglebeamSonar, use one of them in your configuration"
            )

        if "MultSigma" in self.config and "MultCov" in self.config:
            raise ValueError(
                "Can't set both MultSigma and MultCov in GPUSinglebeamSonar, use one of them in your configuration"
            )

        self.shape = [b_range]

        super(GPUSinglebeamSonar, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return self.shape


class RaycastImagingSonar(HoloOceanSensor):
    """Simulates a Imaging sonar.

    The ``configuration`` block (see :ref:`configuration-block`) accepts any of
    the options in the following sections.

    **Basic Configuration**

    - ``Azimuth``: Azimuth (side to side) aperture in degrees. Defaults to 120 deg.
    - ``Elevation``: Elevation (up and down) aperture in degrees. Defaults to 20 deg.
    - ``RangeMin``: Minimum range visible in meters. Defaults to 0.1 m.
    - ``RangeMax``: Maximum range visible in meters. Defaults to 10 m.
    - ``RangeBins``/``RangeRes``: Set only one of these two options. The number of range bins for the sonar image, or the resolution (in meters) for each bin. Defaults to 512 range bins.
    - ``AzimuthBins``/``AzimuthRes``: Set only one of these two options. The number of azimuth bins for the sonar image, or the resolution (in degrees) for each bin. Defaults to 512 azimuth bins.

    **Noise Configuration**

    - ``AddSigma``/``AddCov``: Additive noise std/covariance from a Rayleigh distribution. Needs to be a float. Set one or the other. Defaults to 0, or off.
    - ``MultSigma``/``MultCov``: Multiplication noise std/covariance from a normal distribution. Needs to be a float. Set one or the other. Defaults to 0, or off.

    **Advanced Configuration**

    - ``AzimuthRayCount``/``AzimuthRayRes``: Setting these is usually unnecessary. The default is determined based off of the other sensor parameters. If you do set these, only set one of the two options. The number of rays used in the azimuth, or the resolution for tha ray spacing across the azimuth.
    - ``ElevationRayCount``/``ElevationRayRes``: Setting these is usually unnecessary. The default is determined based off of the other sensor parameters. If you do set these, only set one of the two options. The number of rays used in the elevation, or the resolution for tha ray spacing across the elevation.
    - ``ViewRegion``: Turns on a green outline of the visible region. Defaults to False.
    - ``ViewRays``: Turns on green lines that show all of the rays. Defaults to False.
    - ``ViewPoints``: Turns on red points where rays encounter any collisions within the sensor field of view. Defaults to False.
    - ``WaterDensity``: Density of water in kg/m^3. Defaults to 997.
    - ``WaterSpeedSound``: Speed of sound in water in m/s. Defaults to 1480.
    - ``IgnorePlants``: Whether or not the sonar will ignore plants. Defaults to False.

    """

    sensor_type = "RaycastImagingSonar"

    def __init__(
        self,
        client,
        agent_name,
        agent_type,
        name="RaycastImagingSonar",
        config=None,
    ):
        self.config = (
            {} if config is None else config
        )  # ensure an empty dictionary exists if no config is given

        ## Error handling

        if "RangeBins" in self.config and "RangeRes" in self.config:
            raise ValueError(
                "Can't set both RangeBins and RangeRes in RaycastImagingSonar, use one or the other in your configuration"
            )
        if "AzimuthBins" in self.config and "AzimuthRes" in self.config:
            raise ValueError(
                "Can't set both AzimuthBins and AzimuthRes in RaycastImagingSonar, use one or the other in your configuration"
            )
        if "AddSigma" in self.config and "AddCov" in self.config:
            raise ValueError(
                "Can't set both AddSigma and AddCov in RaycastImagingSonar, use one or the other in your configuration"
            )
        if "MultSigma" in self.config and "MultCov" in self.config:
            raise ValueError(
                "Can't set both MultSigma and MultCov in RaycastImagingSonar, use one or the other in your configuration"
            )
        if "AzimuthRayCount" in self.config and "AzimuthRayRes" in self.config:
            raise ValueError(
                "Can't set both AzimuthRayCount and AzimuthRayRes in RaycastImagingSonar, use one or the other in your configuration"
            )
        if "ElevationRayCount" in self.config and "ElevationRayRes" in self.config:
            raise ValueError(
                "Can't set both ElevationRayCount and ElevationRayRes in RaycastImagingSonar, use one or the other in your configuration"
            )

        ## Set all default values (this will ignore / retrieve any values that the user set)

        # Basic Config
        min_range = self.config.setdefault("RangeMin", 0.1)
        max_range = self.config.setdefault("RangeMax", 10)
        azim_aperture = self.config.setdefault("Azimuth", 120)
        elev_aperture = self.config.setdefault("Elevation", 20)

        if (
            "RangeRes" not in self.config
        ):  # User sets one and the other is calculated, but both are used by the engine
            range_bins = self.config.setdefault("RangeBins", 512)
            range_res = (max_range - min_range) / range_bins
            self.config.setdefault("RangeRes", range_res)
        else:
            range_bins = int(np.ceil((max_range - min_range) / self.config["RangeRes"]))
            range_bins_updated = self.config.setdefault("RangeBins", range_bins)
            # The resolution that was passed in may not evenly divide the range, so we determine the closest resolution (ensuring that the new resolution <= user input) and update the config
            range_res = (max_range - min_range) / range_bins_updated
            self.config.setdefault("RangeRes", range_res)

        if (
            "AzimuthRes" not in self.config
        ):  # User sets one and the other is calculated, but both are used by the engine
            azim_bins = self.config.setdefault("AzimuthBins", 512)
            azim_res = azim_aperture / azim_bins
            self.config.setdefault("AzimuthRes", azim_res)
        else:
            azim_bins = int(np.ceil(azim_aperture / self.config["AzimuthRes"]))
            azim_bins_updated = self.config.setdefault("AzimuthBins", azim_bins)
            # The resolution that was passed in may not evenly divide the azimuth, so we determine the closest resolution (ensuring that the new resolution <= user input) and update the config
            azim_res = azim_aperture / azim_bins_updated
            self.config.setdefault("AzimuthRes", azim_res)

        # Noise config
        if "AddCov" not in self.config:
            self.config.setdefault("AddSigma", 0)
        if "MultCov" not in self.config:
            self.config.setdefault("MultSigma", 0)

        # Advanced config
        if "AzimuthRayCount" not in self.config and "AzimuthRayRes" not in self.config:
            azim_rayres = (azim_aperture / 2) - np.rad2deg(
                np.arccos(
                    (max_range * np.cos(np.deg2rad(azim_aperture / 2)))
                    / (max_range - range_res)
                )
            )
            self.config.setdefault("AzimuthRayRes", azim_rayres)
            azim_raycount = int(np.ceil(azim_aperture / azim_rayres)) + 1
            self.config.setdefault("AzimuthRayCount", azim_raycount)
        elif "AzimuthRayCount" in self.config:
            azim_raycount = self.config["AzimuthRayCount"]
            azim_rayres = azim_aperture / (azim_raycount - 1)
            self.config.setdefault("AzimuthRayRes", azim_rayres)
        else:
            azim_rayres = self.config["AzimuthRayRes"]
            azim_raycount = int(np.ceil(azim_aperture / azim_rayres)) + 1
            self.config.setdefault("AzimuthRayCount", azim_raycount)

        if (
            "ElevationRayCount" not in self.config
            and "ElevationRayRes" not in self.config
        ):
            elev_rayres_geom = (elev_aperture / 2) - np.rad2deg(
                np.arccos(
                    (max_range * np.cos(np.deg2rad(elev_aperture / 2)))
                    / (max_range - range_res)
                )
            )
            # Use the stricter (smaller) of the two angular step sizes
            elev_rayres = min(azim_rayres, elev_rayres_geom)
            self.config.setdefault("ElevationRayRes", elev_rayres)
            elev_raycount = int(np.ceil(elev_aperture / elev_rayres)) + 1
            self.config.setdefault("ElevationRayCount", elev_raycount)
        elif "ElevationRayCount" in self.config:
            elev_raycount = self.config["ElevationRayCount"]
            elev_rayres = elev_aperture / (elev_raycount - 1)
            self.config.setdefault("ElevationRayRes", elev_rayres)
        else:
            elev_rayres = self.config["ElevationRayRes"]
            elev_raycount = int(np.ceil(elev_aperture / elev_rayres)) + 1
            self.config.setdefault("ElevationRayCount", elev_raycount)

        self.config.setdefault("ViewRegion", False)
        self.config.setdefault("ViewRays", False)
        self.config.setdefault("ViewPoints", False)
        self.config.setdefault("WaterDensity", 997)
        self.config.setdefault("WaterSpeedSound", 1480)

        print("Azimuth Rays", azim_raycount)
        print("Elevation Rays", elev_raycount)
        # print("Azimuth Res", azim_rayres)
        # print("Elevation Res", elev_rayres)

        self.shape = (range_bins, azim_bins)

        ## Initialize the parent class
        super(RaycastImagingSonar, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return self.shape


class GPUImagingSonar(HoloOceanSensor):
    """Simulates an imaging sonar. Utilizes the rendering pipeline for gpu acceleration.

    The ``configuration`` block (see :ref:`configuration-block`) accepts any of
    the options in the following sections.

    **Basic Configuration**

    - ``RangeMin``: Minimum range visible in meters. Defaults to 0.1 m.
    - ``RangeMax``: Maximum range visible in meters. Defaults to 10 m.
    - ``Azimuth``: Azimuth (side to side) aperture in degrees. Defaults to 120 deg.
    - ``Elevation``: Elevation (up and down) aperture in degrees. Defaults to 20 deg.
    - ``RangeBins``/``RangeRes``: Set only one of these two options. The number of range bins for the sonar image, or the resolution (in meters) for each bin. Defaults to 512 range bins.
    - ``AzimuthBins``/``AzimuthRes``: Set only one of these two options. The number of azimuth bins for the sonar image, or the resolution (in degrees) for each bin. Defaults to 512 azimuth bins.

    **Noise Configuration**

    - ``AddSigma``/``AddCov``: Additive noise std/covariance from a Rayleigh distribution. Needs to be a float. Set one or the other. Defaults to 0, or off.
    - ``MultSigma``/``MultCov``: Multiplication noise std/covariance from a normal distribution. Needs to be a float. Set one or the other. Defaults to 0, or off.

    **Advanced Configuration**

    - ``ResolutionX``: Resolution of GPU sonar, usually a value between 5000 - 10000.
    - ``ViewRegion``: Turns on a green outline of the visible region. Defaults to False.
    - ``WaterDensity``: Density of water in kg/m^3. Defaults to 997.
    - ``WaterSpeedSound``: Speed of sound in water in m/s. Defaults to 1480.
    - ``IgnorePlants``: Whether or not the sonar will ignore plants. Defaults to False.

    **Startup warm-up**: unlike raycast-based sensors, this sensor's first reading after being
    added (via the initial scenario or a runtime ``add_sensors()``) comes back as zeros rather
    than real data (observed: exactly 1 tick), not garbage or an error. The underlying cause is
    ordinary for a capture-based sensor, not a bug to route around: ``TickSensorComponent``
    requests a scene capture and reads that capture's render target in the *same* tick, but the
    capture itself completes on the render thread, so the read sees last tick's content -- nothing,
    on the very first tick. If your code ticks once right after adding this sensor and expects a
    populated reading immediately, discard that first tick (or wait for the first non-zero read)
    instead of treating an all-zero first capture as an error.
    """

    sensor_type = "GPUImagingSonar"

    def __init__(
        self,
        client,
        agent_name,
        agent_type,
        name="GPUImagingSonar",
        config=None,
    ):
        self.config = {} if config is None else config

        b_range = 512
        b_azimuth = 512
        min_range = self.config.setdefault("RangeMin", 0.1)
        max_range = self.config.setdefault("RangeMax", 10)
        azimuth = self.config.setdefault("Azimuth", 120)
        self.config.setdefault("Elevation", 20)

        ## Error handling

        if "RangeBins" in self.config and "RangeRes" in self.config:
            raise ValueError(
                "Can't set both RangeBins and RangeRes in GPUImagingSonar, use one or the other in your configuration"
            )
        elif "RangeBins" in self.config:
            b_range = self.config["RangeBins"]
        elif "RangeRes" in self.config:
            b_range = int((max_range - min_range) // self.config["RangeRes"])

        if "AzimuthBins" in self.config and "AzimuthRes" in self.config:
            raise ValueError(
                "Can't set both AzimuthBins and AzimuthRes in GPUImagingSonar, use one or the other in your configuration"
            )
        elif "AzimuthBins" in self.config:
            b_azimuth = self.config["AzimuthBins"]
        elif "AzimuthRes" in self.config:
            b_azimuth = int(azimuth // self.config["AzimuthRes"])

        if "AddSigma" in self.config and "AddCov" in self.config:
            raise ValueError(
                "Can't set both AddSigma and AddCov in GPUImagingSonar, use one or the other in your configuration"
            )

        if "MultSigma" in self.config and "MultCov" in self.config:
            raise ValueError(
                "Can't set both MultSigma and MultCov in GPUImagingSonar, use one or the other in your configuration"
            )

        self.shape = (b_range, b_azimuth)

        super(GPUImagingSonar, self).__init__(
            client, agent_name, agent_type, name=name, config=self.config
        )

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return self.shape


class ProfilingSonar(ImagingSonar):
    """Simulates a multibeam profiling sonar. This is largely based off of the imaging sonar (:class:`~holoocean.sensors.ImagingSonar`), just with
    different defaults. See :ref:`configure-octree` for more on how to configure the octree that is used.

    **Configuration**

    The ``configuration`` block (see :ref:`configuration-block`) accepts any of
    the options in the following sections.

    **Basic Configuration**

    - ``Azimuth``: Azimuth (side to side) angle visible in degrees, defaults to 120.
    - ``Elevation``: Elevation angle (up and down) visible in degrees, defaults to 1.
    - ``RangeMin``: Minimum range visible in meters, defaults to 0.5.
    - ``RangeMax``: Maximum range visible in meters, defaults to 75.
    - ``RangeBins``/``RangeRes``: Number of range bins of resulting image, or resolution (length in meters) of each bin. Set one or the other. Defaults to 750 bins.
    - ``AzimuthBins``/``AzimuthRes``: Number of azimuth bins of resulting image, or resolution (length in degrees) of each bin. Set one or the other. Defaults to 480 bins.

    **Noise Configuration**

    - ``AddSigma``/``AddCov``: Additive noise std/covariance from a Rayleigh distribution. Needs to be a float. Set one or the other. Defaults to 0, or off.
    - ``MultSigma``/``MultCov``: Multiplication noise std/covariance from a normal distribution. Needs to be a float. Set one or the other. Defaults to 0, or off.
    - ``MultiPath``: Whether to compute multipath or not. Defaults to False.
    - ``ClusterSize``: Size of cluster when multipath is enabled. Defaults to 5.
    - ``ScaleNoise``: Whether to scale the returned intensities or not. Defaults to False.
    - ``AzimuthStreaks``: What sort of azimuth artifacts to introduce. -1 is a removal artifact, 0 is no artifact, and 1 is increased gain artifact. Defaults to 0.
    - ``RangeSigma``: Additive noise std from an exponential distribution that will be added to the range measurements, and the intensities will be scaled by the pdf. Needs to be a float. Defaults to 0, or off.

    **Advanced Configuration**

    - ``ShowWarning``: Whether to show on screen warning about sonar computation happening. Defaults to True.
    - ``ElevationBins``/``ElevationRes``: Number of elevation bins used when shadowing is done, or resolution (length in degrees) of each bin. Set one or the other. By default this is computed based on the octree size and the min/max range. Should only be set if shadowing isn't working.
    - ``InitOctreeRange``: Upon startup, all mid-level octrees within this distance of the agent will be created.
    - ``ViewRegion``: Turns on green lines to see visible region. Defaults to False.
    - ``ViewOctree``: What octree leaves to show. Less than -1 means none, -1 means all, and anything greater than or equal to 0 shows the corresponding beam index. Defaults to -10.
    - ``ShadowEpsilon``: What constitutes a break between clusters when shadowing. Defaults to 4*OctreeMin.
    - ``WaterDensity``: Density of water in kg/m^3. Defaults to 997.
    - ``WaterSpeedSound``: Speed of sound in water in m/s. Defaults to 1480.
    - ``UseApprox``: Whether to use the faster approximation of Atan2 or the slower exact implementation. Defaults to True.

    """

    sensor_type = "ProfilingSonar"

    def __init__(
        self, client, agent_name, agent_type, name="ProfilingSonar", config=None
    ):
        if "RangeMin" not in config:
            config["RangeMin"] = 0.5

        if "RangeMax" not in config:
            config["RangeMax"] = 75

        if "RangeBins" not in config and "RangeRes" not in config:
            config["RangeBins"] = 750

        if "AzimuthBins" not in config and "AzimuthRes" not in config:
            config["AzimuthBins"] = 480

        super(ProfilingSonar, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )


class RaycastProfilingSonar(RaycastImagingSonar):
    """Simulates a Profiling sonar.

    The ``configuration`` block (see :ref:`configuration-block`) accepts any of
    the options in the following sections.

    **Basic Configuration**

    - ``Azimuth``: Azimuth (side to side) aperture in degrees. Defaults to 120 deg.
    - ``Elevation``: Elevation (up and down) aperture in degrees. Defaults to 1 deg.
    - ``RangeMin``: Minimum range visible in meters. Defaults to 0.5 m.
    - ``RangeMax``: Maximum range visible in meters. Defaults to 75 m.
    - ``RangeBins``/``RangeRes``: Set only one of these two options. The number of range bins for the sonar image, or the resolution (in meters) for each bin. Defaults to 750 range bins.
    - ``AzimuthBins``/``AzimuthRes``: Set only one of these two options. The number of azimuth bins for the sonar image, or the resolution (in degrees) for each bin. Defaults to 480 azimuth bins.

    **Noise Configuration**

    - ``AddSigma``/``AddCov``: Additive noise std/covariance from a Rayleigh distribution. Needs to be a float. Set one or the other. Defaults to 0, or off.
    - ``MultSigma``/``MultCov``: Multiplication noise std/covariance from a normal distribution. Needs to be a float. Set one or the other. Defaults to 0, or off.

    **Advanced Configuration**

    - ``AzimuthRayCount``/``AzimuthRayRes``: Setting these is usually unnecessary. The default is determined based off of the other sensor parameters. If you do set these, only set one of the two options. The number of rays used in the azimuth, or the resolution for tha ray spacing across the azimuth.
    - ``ElevationRayCount``/``ElevationRayRes``: Setting these is usually unnecessary. The default is determined based off of the other sensor parameters. If you do set these, only set one of the two options. The number of rays used in the elevation, or the resolution for tha ray spacing across the elevation.
    - ``ViewRegion``: Turns on a green outline of the visible region. Defaults to False.
    - ``ViewRays``: Turns on green lines that show all of the rays. Defaults to False.
    - ``ViewPoints``: Turns on red points where rays encounter any collisions within the sensor field of view. Defaults to False.
    - ``WaterDensity``: Density of water in kg/m^3. Defaults to 997.
    - ``WaterSpeedSound``: Speed of sound in water in m/s. Defaults to 1480.
    - ``IgnorePlants``: Whether or not the sonar will ignore plants. Defaults to False.

    """

    sensor_type = "RaycastProfilingSonar"

    def __init__(
        self, client, agent_name, agent_type, name="RaycastProfilingSonar", config=None
    ):
        self.config = {} if config is None else config

        # Apply profiling sonar defaults before passing to RaycastImagingSonar
        self.config.setdefault("RangeMin", 0.5)
        self.config.setdefault("RangeMax", 75)
        self.config.setdefault("Azimuth", 120)
        self.config.setdefault("Elevation", 1)

        if "RangeBins" not in self.config and "RangeRes" not in self.config:
            self.config["RangeBins"] = 750

        if "AzimuthBins" not in self.config and "AzimuthRes" not in self.config:
            self.config["AzimuthBins"] = 480

        super(RaycastProfilingSonar, self).__init__(
            client, agent_name, agent_type, name=name, config=self.config
        )


class GPUProfilingSonar(GPUImagingSonar):
    """Simulates a multibeam profiling sonar. Utilizes the rendering pipeline for gpu acceleration. This is largely based off of the imaging sonar with different defaults.

    The ``configuration`` block (see :ref:`configuration-block`) accepts any of
    the options in the following sections.

    **Basic Configuration**

    - ``RangeMin``: Minimum range visible in meters. Defaults to 0.5 m.
    - ``RangeMax``: Maximum range visible in meters. Defaults to 75 m.
    - ``Azimuth``: Azimuth (side to side) aperture in degrees. Defaults to 120 deg.
    - ``Elevation``: Elevation (up and down) aperture in degrees. Defaults to 1 deg.
    - ``RangeBins``/``RangeRes``: Set only one of these two options. The number of range bins for the sonar image, or the resolution (in meters) for each bin. Defaults to 750 range bins.
    - ``AzimuthBins``/``AzimuthRes``: Set only one of these two options. The number of azimuth bins for the sonar image, or the resolution (in degrees) for each bin. Defaults to 480 azimuth bins.

    **Noise Configuration**

    - ``AddSigma``/``AddCov``: Additive noise std/covariance from a Rayleigh distribution. Needs to be a float. Set one or the other. Defaults to 0, or off.
    - ``MultSigma``/``MultCov``: Multiplication noise std/covariance from a normal distribution. Needs to be a float. Set one or the other. Defaults to 0, or off.

    **Advanced Configuration**

    - ``ResolutionX``: Resolution of GPU sonar, usually a value between 1000 - 5000.
    - ``ViewRegion``: Turns on a green outline of the visible region. Defaults to False.
    - ``WaterDensity``: Density of water in kg/m^3. Defaults to 997.
    - ``WaterSpeedSound``: Speed of sound in water in m/s. Defaults to 1480.
    - ``IgnorePlants``: Whether or not the sonar will ignore plants. Defaults to False.

    """

    sensor_type = "GPUProfilingSonar"

    def __init__(
        self,
        client,
        agent_name,
        agent_type,
        name="GPUProfilingSonar",
        config=None,
    ):
        self.config = {} if config is None else config

        self.config.setdefault("RangeMin", 0.5)
        self.config.setdefault("RangeMax", 75)
        self.config.setdefault("Azimuth", 120)
        self.config.setdefault("Elevation", 1)

        if "RangeBins" not in self.config and "RangeRes" not in self.config:
            self.config["RangeBins"] = 750

        if "AzimuthBins" not in self.config and "AzimuthRes" not in self.config:
            self.config["AzimuthBins"] = 480

        super(GPUProfilingSonar, self).__init__(
            client, agent_name, agent_type, name=name, config=self.config
        )


class DVLSensor(HoloOceanSensor):
    """Doppler Velocity Log Sensor.

    Returns a 1D numpy array of::

       [velocity_x, velocity_y, velocity_z, range_x_forw, range_y_forw, range_x_back, range_y_back]

    With the range potentially not returning if ``ReturnRange`` is set to false.

    **Configuration**

    The ``configuration`` block (see :ref:`configuration-block`) accepts the
    following options:

    - ``Elevation``: Angle of each acoustic beam off z-axis pointing down. Only used for noise/visualization. Defaults to 22.5 degrees => 45 field of view.
    - ``DebugLines``: Whether to show lines of each beam. Defaults to false.
    - ``VelSigma``/``VelCov``: Covariance/Std to be applied to each beam velocity. Can be scalar, 4-vector or 4x4-matrix. Set one or the other. Defaults to 0 => no noise.
    - ``ReturnRange``: Boolean of whether range of beams should also be returned. Defaults to true.
    - ``MaxRange``: Maximum range that can be returned by the beams.
    - ``RangeSigma``/``RangeCov``: Covariance/Std to be applied to each beam range. Can be scalar, 4-vector or 4x4-matrix. Set one or the other. Defaults to 0 => no noise.

    """

    sensor_type = "DVLSensor"

    def __init__(self, client, agent_name, agent_type, name="DVLSensor", config=None):
        self.config = {} if config is None else config

        return_range = self.config.get("ReturnRange", True)

        if "VelSigma" in self.config and "VelCov" in self.config:
            raise ValueError(
                "Can't set both VelSigma and VelCov in DVLSensor, use one of them in your configuration"
            )

        if "RangeSigma" in self.config and "RangeCov" in self.config:
            raise ValueError(
                "Can't set both RangeSigma and RangeCov in DVLSensor, use one of them in your configuration"
            )

        self.shape = [7] if return_range else [3]

        super(DVLSensor, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return self.shape


class AcousticBeaconSensor(HoloOceanSensor):
    """Acoustic Beacon Sensor. Can send message to other beacon from the :meth:`~holoocean.HoloOceanEnvironment.send_acoustic_message` command.

    Returning array depends on sent message type. Note received message will be delayed due to time of
    acoustic wave traveling. Possibly message types are, with ϕ representing the azimuth, ϴ
    elevation, r range, and d depth in water,

    - ``OWAY``: One way message that sends ``["OWAY", from_sensor, payload]``
    - ``OWAYU``: One way message that sends ``["OWAYU", from_sensor, payload, ϕ, ϴ]``
    - ``MSG_REQ``: Requests a return message of MSG_RESP and sends ``["MSG_REQ", from_sensor, payload]``
    - ``MSG_RESP``: Return message that sends ``["MSG_RESP", from_sensor, payload]``
    - ``MSG_REQU``: Requests a return message of MSG_RESPU and sends ``["MSG_REQU", from_sensor, payload, ϕ, ϴ]``
    - ``MSG_RESPU``: Return message that sends ``["MSG_RESPU", from_sensor, payload, ϕ, ϴ, r]``
    - ``MSG_REQX``: Requests a return message of MSG_RESPX and sends ``["MSG_REQX", from_sensor, payload, ϕ, ϴ, d]``
    - ``MSG_RESPX``: Return message that sends ``["MSG_RESPX", from_sensor, payload, ϕ, ϴ, r, d]``

    These messages types are based on the `Blueprint Subsea SeaTrac X150 <https://www.blueprintsubsea.com/pages/product.php?PN=BP00795>`_

    **Configuration**

    The ``configuration`` block (see :ref:`configuration-block`) accepts the
    following options:

    - ``id``: Id of this sensor. If not given, they are numbered sequentially.
    - ``CheckVisible``: Whether to check for linear line of sight to vehicle when verify message will be received. Used when sending data. Defaults to false.
    - ``MaxDistance``: Max Distance in meters of AcousticBeacon. Used when sending data. Defaults to no max distance.
    - ``DistanceSigma``/``DistanceCov``: Determines the standard deviation/covariance of the noise on MaxDistance. Must be scalar value. (default 0 => no noise)
    """

    sensor_type = "AcousticBeaconSensor"
    instances = dict()

    def __init__(
        self,
        client,
        agent_name,
        agent_type,
        name="AcousticBeaconSensor",
        config=None,
    ):
        self.sending_to = []

        # A shape-probe construction (see SHAPE_PROBE_SENSOR_NAME) only needs the buffer shape
        # from the base-class __init__ below -- it must NOT touch the process-wide `instances`
        # registry, since that registry is keyed by this sensor's user-configured numeric id, and
        # the probe uses the exact same config/id as the real sensor built moments later. Letting
        # the probe register would permanently steal that id (the probe is never torn down: it's
        # only reachable via `instances`, which is what registration itself would create), leaving
        # the real sensor renumbered and any send_acoustic_message() using the configured id
        # silently routed to this dead, engine-disconnected probe instead of the real one.
        if name != SHAPE_PROBE_SENSOR_NAME:
            # assign an id. `instances` is a process-wide registry (not scoped to one
            # HoloOceanEnvironment), so a pytest session that builds several environments one
            # after another (e.g. one per vehicle type, module-scoped fixtures re-parametrized
            # over a test file) leaves *other*, already-finished environments' beacons sitting in
            # here forever -- only entries belonging to *this* construction's own client are a
            # real collision; anything else is leftover from an unrelated, dead environment and
            # must be ignored, the same way SpawnAgentCommand on the engine side only refuses a
            # duplicate agent name when the existing entry is still a live agent.
            #
            # Fail loudly on a genuine same-environment collision rather than silently handing
            # this sensor a *different* id than its config asked for: a mix of explicit and
            # auto-assigned ids in one scenario used to let an earlier, auto-numbered sensor
            # silently steal an id a later sensor explicitly requests, since auto-assignment only
            # ever looks at ids already taken *so far*, not ids a not-yet-constructed sensor will
            # ask for. Give every AcousticBeaconSensor in a scenario an explicit, unique 'id', or
            # omit 'id' on all of them so they auto-number in declaration order, to avoid this
            # entirely.
            live = [i for i in self.__class__.instances.values() if i._client is client]
            curr_ids = set(i.id for i in live)
            if "id" in config:
                if config["id"] in curr_ids:
                    raise HoloOceanConfigurationException(
                        f"AcousticBeaconSensor '{name}' requested id {config['id']!r}, but that "
                        f"id is already assigned to another AcousticBeaconSensor in this "
                        f"scenario. Give every AcousticBeaconSensor an explicit, unique 'id', or "
                        f"omit 'id' on all of them so they auto-number in declaration order."
                    )
                self.id = config["id"]
            elif len(curr_ids) == 0:
                self.id = 0
            else:
                all_ids = set(range(max(curr_ids) + 2))
                self.id = min(all_ids - curr_ids)

            # keep running list of all beacons
            self.__class__.instances[self.id] = self
        else:
            self.id = None

        super(AcousticBeaconSensor, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return [4]

    @property
    def status(self):
        if len(self.sending_to) == 0:
            return "Idle"
        else:
            return "Transmitting"

    def send_message(self, id_to, msg_type, msg_data):
        # Clean out id_to parameters
        if id_to == -1 or id_to == "all":
            id_to = list(self.__class__.instances.keys())
            id_to.remove(self.id)
        if isinstance(id_to, int):
            id_to = [id_to]

        # Don't transmit if a message is still waiting to be received
        if self.status == "Transmitting":
            print(f"Beacon {self.id} is still transmitting")
        # otherwise transmit
        else:
            for i in id_to:
                beacon = self.__class__.instances[i]
                command = SendAcousticMessageCommand(
                    self.agent_name, self.name, beacon.agent_name, beacon.name
                )
                self._client.command_center.enqueue_command(command)

                self.sending_to.append(i)

                beacon.msg_data = msg_data
                beacon.msg_type = msg_type

    @property
    def sensor_data(self):
        if ~np.any(np.isnan(self._sensor_data_buffer)):
            # get all beacons sending messages
            sending = [
                i
                for i, val in self.__class__.instances.items()
                if val.status == "Transmitting"
            ]

            # make sure exactly one person is sending messages
            if len(sending) != 1:
                data = None
                # reset all sending beacons since they got muddled
                for i in sending:
                    self.__class__.instances[i].sending_to = []

            # If the message failed to be received b/c of obstacles
            elif np.all(self._sensor_data_buffer == -1):
                data = None
                self.__class__.instances[sending[0]].sending_to = []

            # otherwise parse through type
            else:
                from_sensor = sending[0]
                # stop sending to this beacon
                self.__class__.instances[from_sensor].sending_to.remove(self.id)

                data = [self.msg_type, from_sensor, self.msg_data]

                phi, theta, dist, depth = self._sensor_data_buffer

                if self.msg_type == "OWAY":
                    pass
                elif self.msg_type == "OWAYU":
                    data.extend([phi, theta])
                elif self.msg_type == "MSG_REQ":
                    self.send_message(from_sensor, "MSG_RESP", None)
                elif self.msg_type == "MSG_RESP":
                    pass
                elif self.msg_type == "MSG_REQU":
                    self.send_message(from_sensor, "MSG_RESPU", None)
                    data.extend([phi, theta])
                elif self.msg_type == "MSG_RESPU":
                    data.extend([phi, theta, dist])
                elif self.msg_type == "MSG_REQX":
                    self.send_message(from_sensor, "MSG_RESPX", None)
                    data.extend([phi, theta, depth])
                elif self.msg_type == "MSG_RESPX":
                    data.extend([phi, theta, dist, depth])
                else:
                    raise ValueError("Invalid Acoustic MSG type")

            # reset buffer
            self.msg_data = None
            self.msg_type = None

            return data

        else:
            return None

    def reset(self):
        # Drop only this client's own beacons -- `instances` is process-wide, so wiping it
        # entirely would also erase tracking for any other still-live HoloOceanEnvironment in the
        # same process (e.g. multiple environments run concurrently for RL training).
        self.__class__.instances = {
            i: s
            for i, s in self.__class__.instances.items()
            if s._client is not self._client
        }


class OpticalModemSensor(HoloOceanSensor):
    """Handles communication between agents using an optical modem. Can send message to other modem from the :meth:`~holoocean.HoloOceanEnvironment.send_optical_message` command.

    **Configuration**

    The ``configuration`` block (see :ref:`configuration-block`) accepts the
    following options:

    - ``id``: Id of this sensor. If not given, they are numbered sequentially.
    - ``MaxDistance``: Max Distance in meters of OpticalModem. Used when sending data. (default 50)
    - ``DistanceSigma``/``DistanceCov``: Determines the standard deviation/covariance of the noise on MaxDistance. Must be scalar value. (default 0 => no noise)
    - ``LaserAngle``: Angle of lasers from origin. Measured in degrees. Used when sending data. (default 60)
    - ``AngleSigma``/``AngleCov``: Determines the standard deviation of the noise on LaserAngle. Must be scalar value. (default 0 => no noise)
    - ``LaserDebug``: Show debug traces. (default false)
    - ``DebugNumSides``: Number of sides on the debug cone. (default 72)

    """

    sensor_type = "OpticalModemSensor"
    instances = dict()

    def __init__(
        self,
        client,
        agent_name,
        agent_type,
        name="OpticalModemSensor",
        config=None,
    ):
        self.config = {} if config is None else config

        if "DistanceSigma" in self.config and "DistanceCov" in self.config:
            raise ValueError(
                "Can't set both DistanceSigma and DistanceCov in OpticalModemSensor, use one of them in your configuration"
            )

        if "AngleSigma" in self.config and "AngleCov" in self.config:
            raise ValueError(
                "Can't set both AngleSigma and AngleCov in OpticalModemSensor, use one of them in your configuration"
            )

        self.sending_to = []

        # See the matching comment in AcousticBeaconSensor.__init__: a shape-probe construction
        # must not register into the process-wide `instances` registry, or it permanently steals
        # the real sensor's configured id.
        if name != SHAPE_PROBE_SENSOR_NAME:
            # assign an id. See the matching comment in AcousticBeaconSensor.__init__: `instances`
            # is process-wide, not scoped to one HoloOceanEnvironment, so only entries belonging
            # to *this* construction's own client are a real collision -- anything else is
            # leftover from an unrelated, dead environment and must be ignored.
            #
            # Fail loudly on a genuine same-environment collision rather than silently handing
            # this sensor a *different* id than its config asked for: a mix of explicit and
            # auto-assigned ids in one scenario used to let an earlier, auto-numbered sensor
            # silently steal an id a later sensor explicitly requests, since auto-assignment only
            # ever looks at ids already taken *so far*, not ids a not-yet-constructed sensor will
            # ask for. Give every OpticalModemSensor in a scenario an explicit, unique 'id', or
            # omit 'id' on all of them so they auto-number in declaration order, to avoid this
            # entirely.
            live = [i for i in self.__class__.instances.values() if i._client is client]
            curr_ids = set(i.id for i in live)
            if "id" in config:
                if config["id"] in curr_ids:
                    raise HoloOceanConfigurationException(
                        f"OpticalModemSensor '{name}' requested id {config['id']!r}, but that "
                        f"id is already assigned to another OpticalModemSensor in this "
                        f"scenario. Give every OpticalModemSensor an explicit, unique 'id', or "
                        f"omit 'id' on all of them so they auto-number in declaration order."
                    )
                self.id = config["id"]
            elif len(curr_ids) == 0:
                self.id = 0
            else:
                all_ids = set(range(max(curr_ids) + 2))
                self.id = min(all_ids - curr_ids)

            # keep running list of all beacons
            self.__class__.instances[self.id] = self
        else:
            self.id = None

        super(OpticalModemSensor, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )

    def send_message(self, id_to, msg_data):
        # Clean out id_to parameters
        if id_to == -1 or id_to == "all":
            id_to = list(self.__class__.instances.keys())
            id_to.remove(self.id)
        if isinstance(id_to, int):
            id_to = [id_to]

        for i in id_to:
            modem = self.__class__.instances[i]
            command = SendOpticalMessageCommand(
                self.agent_name, self.name, modem.agent_name, modem.name
            )
            self._client.command_center.enqueue_command(command)

            modem.msg_data = msg_data

    @property
    def sensor_data(self):
        if len(self._sensor_data_buffer) > 0 and self._sensor_data_buffer:
            data = self.msg_data
        else:
            data = None

        # reset buffer
        self.msg_data = None
        return data

    @property
    def dtype(self):
        return np.bool_

    @property
    def data_shape(self):
        return [1]

    def reset(self):
        # See the matching comment in AcousticBeaconSensor.reset(): drop only this client's own
        # entries, not every OpticalModemSensor from every environment in the process.
        self.__class__.instances = {
            i: s
            for i, s in self.__class__.instances.items()
            if s._client is not self._client
        }


class DepthSensor(HoloOceanSensor):
    """Pressure/Depth Sensor.

    Returns a 1D numpy array of::

       [position_z]

    **Configuration**

    The ``configuration`` block (see :ref:`configuration-block`) accepts the
    following options:

    - ``Sigma``/``Cov``: Covariance/Std to be applied, a scalar. Defaults to 0 => no noise.

    """

    sensor_type = "DepthSensor"

    def __init__(self, client, agent_name, agent_type, name="DepthSensor", config=None):
        self.config = {} if config is None else config

        if "Sigma" in self.config and "Cov" in self.config:
            raise ValueError(
                "Can't set both Sigma and Cov in DepthSensor, use one of them in your configuration"
            )

        super(DepthSensor, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return [1]


class GPSSensor(HoloOceanSensor):
    """Gets the location of the agent in the world if the agent is close enough to the surface.

    Returns coordinates in ``[x, y, z]`` format (see :ref:`coordinate-system`)

    **Configuration**

    The ``configuration`` block (see :ref:`configuration-block`) accepts the
    following options:

    - ``Sigma``/``Cov``: Covariance/Std of measurement. Can be scalar, 3-vector or 3x3-matrix. Set one or the other. Defaults to 0 => no noise.
    - ``Depth``: How deep in the water we can still receive GPS messages in meters. Defaults to 2m.
    - ``DepthSigma``/``DepthCov``: Covariance/Std of depth. Must be a scalar. Set one or the other. Defaults to 0 => no noise.

    """

    sensor_type = "GPSSensor"

    def __init__(self, client, agent_name, agent_type, name="GPSSensor", config=None):
        self.config = {} if config is None else config

        if "Sigma" in self.config and "Cov" in self.config:
            raise ValueError(
                "Can't set both Sigma and Cov in GPSSensor, use one of them in your configuration"
            )

        if "DepthSigma" in self.config and "DepthCov" in self.config:
            raise ValueError(
                "Can't set both DepthSigma and DepthCov in GPSSensor, use one of them in your configuration"
            )

        super(GPSSensor, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return [3]

    @property
    def sensor_data(self):
        if (
            ~np.any(np.isnan(self._sensor_data_buffer))
            and self.tick_count == self.tick_every
        ):
            return self._sensor_data_buffer
        else:
            return None


class MagnetometerSensor(HoloOceanSensor):
    """Gets the global x-axis (or given vector) in the local frame.

    **Configuration**

    The ``configuration`` block (see :ref:`configuration-block`) accepts the
    following options:

    - ``Sigma``/``Cov``: Covariance/Std of measurement. Can be scalar, 3-vector or 3x3-matrix. Set one or the other. Defaults to 0 => no noise.
    - ``MagneticVector``: The given 3-vector to measure in the global frame. Defaults to [1,0,0].

    """

    sensor_type = "MagnetometerSensor"

    def __init__(
        self,
        client,
        agent_name,
        agent_type,
        name="MagnetometerSensor",
        config=None,
    ):
        self.config = {} if config is None else config

        if "Sigma" in self.config and "Cov" in self.config:
            raise ValueError(
                "Can't set both Sigma and Cov in MagnetometerSensor, use one of them in your configuration"
            )

        super(MagnetometerSensor, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return [3]


class CameraSensor(HoloOceanSensor):
    """Captures agent's view.

    The default capture resolution is 256x256x256x4, corresponding to the RGBA channels.
    The resolution can be increased, but will significantly impact performance.

    **Configuration**

    The ``configuration`` block (see :ref:`configuration-block`) accepts the following
    options:

    - ``CaptureWidth`` (int): Width of captured image
    - ``CaptureHeight`` (int): Height of captured image
    - ``FovAngle`` (float): FOV of the Camera (default: 90, min: 0.001, max: 360.0)
    - ``TargetGamma`` (float): Target Gamma of the Camera (default: 1.0)
    - ``ExposureMethod`` (string): Luminance computation method. Four options: ``AEM_Histogram``, ``AEM_Basic``, ``AEM_Manual``, and ``AEM_MAX``
    - ``ExposureCompensation`` (float): Logarithmic adjustment for the exposure. Only used if a tonemapper is specified.  Exposure compensation. Pretested worlds we decided that 4 looked the best (default: 4, min: -15.0, max: 15.0)
    - ``ShutterSpeed`` (float): The camera shutter in seconds. In Unreal, this only affects exposure. (default: 60, min: 1.0, max: 2000.0)
    - ``ISO`` (float): The camera sensor sensitivity in ISO. (default: 100.0, min: 1.0)
    - ``Aperature`` (float): Defines the opening of the camera lens, Aperture is 1/fstop, typical lens go down to f/1.2 (large opening), larger numbers reduce the DOF effect (default: 4.0, min: 1.0, max: 32.0)
    - ``FocalDistance`` (float): Distance in which the Depth of Field effect should be sharp, in unreal units (cm) (default: disabled (i.e. 0.0 in Unreal), min: 0.0, max: 10000.0)
    - ``DepthBlurAmount`` (float): Depth Blur km for 50% (default: disabled (but set to 1.0), min: 0.000001, max: 100.0)
    - ``DepthBlurRadius`` (float): CircleDOF only: Depth blur radius in pixels at 1920x  (default: 0.0. min: 0.0, max: 4.0)
    - ``BladeCount`` (int): Depth of Field Blade Count.  Defines the number of blades of the diaphragm within the lens (min: 4, max: 16)
    - ``DepthOfFieldMinFstop`` (float): Defines the maximum opening of the camera lens to control the curvature of blades of the diaphragm. Set it to 0 to get straight blades. (min: 0.0, max: 32.0)
    - ``FilmSlope`` (float): Film Slope (default: disabled, min: 0.0, max: 1.0)
    - ``FilmToe`` (float): Film Toe (default: disabled, min: 0.0, max: 1.0)
    - ``FilmShoulder`` (float): Overrides the base Film Shoulder (default: disabled, min: 0.0, max: 1.0)
    - ``FilmBlackClip`` (float): Overrides the baseFilm Black Clip (default: disabled, min: 0.0, max: 1.0)
    - ``FilmWhiteClip`` (float): Overrides the baseFile White Clip (default: disabled, min: 0.0, max: 1.0)
    - ``ExposureMinBrightness`` (float): Auto-Exposure minimum adaptation. Eye Adaptation is disabled if Min = Max. (default: disabled, min: -10.0, max: 20.0)
    - ``ExposureMaxBrightness`` (float):  Auto-Exposure maximum adaptation. Eye Adaptation is disabled if Min = Max. (default: disabled, min: -10.0, max: 20.0)
    - ``ExposureSpeedDown`` (float): Overrides base auto exposure speed down (default: disabled, min: 0.02, max: 20.0)
    - ``ExposureSpeedUp`` (float): Overrides base auto exposure speed up (default: disabled, min: 0.02, max: 20.0)
    - ``MotionBlurIntensity`` (float): **Strength of motion blur, 0:off** (default: disabled, min: 0.0, max: 1.0)
    - ``MotionBlurMaxDistortion`` (float): max distortion caused by motion blur, in percent of the screen width, 0:off  (default: disabled, min: 0.0, max: 1.0)
    - ``MotionBlurMinObjectScreenSize`` (float): The minimum projected screen radius for a primitive to be drawn in the velocity pass, percentage of screen width. smaller numbers cause more draw calls, default: 4% (default: 2, min: 0.0, max: 100.0)
    - ``LensFlareIntensity`` (float): Brightness scale of the image cased lens flares (linear) (default: disabled, min: 0.0, max: 16.0)
    - ``BloomIntensity`` (float): Multiplier for all bloom contributions >=0: off, 1(default), >1 brighter (default: 1.0, min: 0.0, max: 8.0)
    - ``WhiteTemp`` (float): Color Grading Temperature (default: disabled, min: 1500.0, max: 15000.0)
    - ``WhiteTint`` (float): Color Grading Tint (default: disabled, min: -1.0, max: 1.0)
    - ``ChromAberrIntensity`` (float): in percent, Scene chromatic aberration / color fringe (camera imperfection) to simulate an artifact that happens in real-world lens, mostly visible in the image corners. (default: disabled, min: 0.0, max: 5.0)
    - ``ChromAberrOffset`` (float): A normalized distance to the center of the framebuffer where the effect takes place. (default: disabled, min: 0.0, max: 1.0)
    - ``MaxViewDistanceOverride`` (float): if > 0, sets a maximum render distance override.  Can be used to cull distant objects from a reflection if the reflecting plane is in an enclosed area like a hallway or room (default: disabled, min: 100, max: 10000)
    """

    sensor_type = "CameraSensor"

    def __init__(
        self, client, agent_name, agent_type, name="CameraSensor", config=None
    ):
        self.config = {} if config is None else config

        width = 256
        height = 256

        if "CaptureHeight" in self.config:
            height = self.config["CaptureHeight"]

        if "CaptureWidth" in self.config:
            width = self.config["CaptureWidth"]

        self.shape = (height, width, 4)

        super(CameraSensor, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )

    @property
    def dtype(self):
        return np.uint8

    @property
    def data_shape(self):
        return self.shape

    def set_ticks_per_capture(self, ticks_per_capture):
        """Sets this CameraSensor to capture a new frame every ticks_per_capture.

        The sensor's image will remain unchanged between captures.

        This method must be called after every call to env.reset.

        Args:
            ticks_per_capture (:obj:`int`): The amount of ticks to wait between camera captures.
        """
        if not isinstance(ticks_per_capture, int) or ticks_per_capture < 1:
            raise HoloOceanConfigurationException(
                "Invalid ticks_per_capture value " + str(ticks_per_capture)
            )

        command_to_send = RGBCameraRateCommand(
            self.agent_name, self.name, ticks_per_capture
        )
        self._client.command_center.enqueue_command(command_to_send)
        self.tick_every = ticks_per_capture


class DepthCamera(HoloOceanSensor):
    """
    Captures agent's view.

    The default capture resolution is 256x256x256x4, corresponding to the RGBA channels.
    The resolution can be increased, but will significantly impact performance.

    **Configuration**

    The ``configuration`` block (see :ref:`configuration-block`) accepts the following
    options:

    - ``CaptureWidth`` (int): Width of captured image
    - ``CaptureHeight`` (int): Height of captured image
    - ``FovAngle`` (float): FOV of the Camera (default: 90, min: 0.001, max: 360.0)
    - ``TargetGamma`` (float): Target Gamma of the Camera (default: 1.0)
    - ``ExposureMethod`` (string): Luminance computation method. Four options: ``AEM_Histogram``, ``AEM_Basic``, ``AEM_Manual``, and ``AEM_MAX``
    - ``ExposureCompensation`` (float): Logarithmic adjustment for the exposure. Only used if a tonemapper is specified.  Exposure compensation. Pretested worlds we decided that 4 looked the best (default: 4, min: -15.0, max: 15.0)
    - ``ShutterSpeed`` (float): The camera shutter in seconds. In Unreal, this only affects exposure. (default: 60, min: 1.0, max: 2000.0)
    - ``ISO`` (float): The camera sensor sensitivity in ISO. (default: 100.0, min: 1.0)
    - ``Aperature`` (float): Defines the opening of the camera lens, Aperture is 1/fstop, typical lens go down to f/1.2 (large opening), larger numbers reduce the DOF effect (default: 4.0, min: 1.0, max: 32.0)
    - ``FocalDistance`` (float): Distance in which the Depth of Field effect should be sharp, in unreal units (cm) (default: disabled (i.e. 0.0 in Unreal), min: 0.0, max: 10000.0)
    - ``DepthBlurAmount`` (float): Depth Blur km for 50% (default: disabled (but set to 1.0), min: 0.000001, max: 100.0)
    - ``DepthBlurRadius`` (float): CircleDOF only: Depth blur radius in pixels at 1920x  (default: 0.0. min: 0.0, max: 4.0)
    - ``BladeCount`` (int): Depth of Field Blade Count.  Defines the number of blades of the diaphragm within the lens (min: 4, max: 16)
    - ``DepthOfFieldMinFstop`` (float): Defines the maximum opening of the camera lens to control the curvature of blades of the diaphragm. Set it to 0 to get straight blades. (min: 0.0, max: 32.0)
    - ``FilmSlope`` (float): Film Slope (default: disabled, min: 0.0, max: 1.0)
    - ``FilmToe`` (float): Film Toe (default: disabled, min: 0.0, max: 1.0)
    - ``FilmShoulder`` (float): Overrides the base Film Shoulder (default: disabled, min: 0.0, max: 1.0)
    - ``FilmBlackClip`` (float): Overrides the baseFilm Black Clip (default: disabled, min: 0.0, max: 1.0)
    - ``FilmWhiteClip`` (float): Overrides the baseFile White Clip (default: disabled, min: 0.0, max: 1.0)
    - ``ExposureMinBrightness`` (float): Auto-Exposure minimum adaptation. Eye Adaptation is disabled if Min = Max. (default: disabled, min: -10.0, max: 20.0)
    - ``ExposureMaxBrightness`` (float):  Auto-Exposure maximum adaptation. Eye Adaptation is disabled if Min = Max. (default: disabled, min: -10.0, max: 20.0)
    - ``ExposureSpeedDown`` (float): Overrides base auto exposure speed down (default: disabled, min: 0.02, max: 20.0)
    - ``ExposureSpeedUp`` (float): Overrides base auto exposure speed up (default: disabled, min: 0.02, max: 20.0)
    - ``MotionBlurIntensity`` (float): **Strength of motion blur, 0:off** (default: disabled, min: 0.0, max: 1.0)
    - ``MotionBlurMaxDistortion`` (float): max distortion caused by motion blur, in percent of the screen width, 0:off  (default: disabled, min: 0.0, max: 1.0)
    - ``MotionBlurMinObjectScreenSize`` (float): The minimum projected screen radius for a primitive to be drawn in the velocity pass, percentage of screen width. smaller numbers cause more draw calls, default: 4% (default: 2, min: 0.0, max: 100.0)
    - ``LensFlareIntensity`` (float): Brightness scale of the image cased lens flares (linear) (default: disabled, min: 0.0, max: 16.0)
    - ``BloomIntensity`` (float): Multiplier for all bloom contributions >=0: off, 1(default), >1 brighter (default: 1.0, min: 0.0, max: 8.0)
    - ``WhiteTemp`` (float): Color Grading Temperature (default: disabled, min: 1500.0, max: 15000.0)
    - ``WhiteTint`` (float): Color Grading Tint (default: disabled, min: -1.0, max: 1.0)
    - ``ChromAberrIntensity`` (float): in percent, Scene chromatic aberration / color fringe (camera imperfection) to simulate an artifact that happens in real-world lens, mostly visible in the image corners. (default: disabled, min: 0.0, max: 5.0)
    - ``ChromAberrOffset`` (float): A normalized distance to the center of the framebuffer where the effect takes place. (default: disabled, min: 0.0, max: 1.0)
    - ``MaxViewDistanceOverride`` (float): if > 0, sets a maximum render distance override.  Can be used to cull distant objects from a reflection if the reflecting plane is in an enclosed area like a hallway or room (default: disabled, min: 100, max: 10000)
    """

    sensor_type = "DepthCamera"

    def __init__(self, client, agent_name, agent_type, name="DepthCamera", config=None):
        self.config = {} if config is None else config

        width = 256
        height = 256

        if "CaptureHeight" in self.config:
            height = self.config["CaptureHeight"]

        if "CaptureWidth" in self.config:
            width = self.config["CaptureWidth"]

        self.shape = (height, width, 4)

        super(DepthCamera, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )

    @property
    def dtype(self):
        return np.uint8

    @property
    def data_shape(self):
        return self.shape

    def set_ticks_per_capture(self, ticks_per_capture):
        """Sets this DepthCamera to capture a new frame every ticks_per_capture.

        The sensor's image will remain unchanged between captures.

        This method must be called after every call to env.reset.

        Args:
            ticks_per_capture (:obj:`int`): The amount of ticks to wait between camera captures.
        """
        if not isinstance(ticks_per_capture, int) or ticks_per_capture < 1:
            raise HoloOceanConfigurationException(
                "Invalid ticks_per_capture value " + str(ticks_per_capture)
            )

        command_to_send = RGBCameraRateCommand(
            self.agent_name, self.name, ticks_per_capture
        )
        self._client.command_center.enqueue_command(command_to_send)
        self.tick_every = ticks_per_capture

    @property
    def sensor_data(self):
        # data: self._sensor_data_buffer
        # It already is a camera_width x camera_height x 4, so we just need to add another channel for converted distances

        # return self._sensor_data_buffer

        # self._sensor_data_buffer[..., 1] = np.zeros(shape=(self.shape[0], self.shape[1]))

        # print(np.concatenate((self._sensor_data_buffer, np.zeros(shape=(self.shape[0], self.shape[1], 1))), axis=2).shape)

        data = {}
        data["image"] = self._sensor_data_buffer
        depth = np.copy(self._sensor_data_buffer).astype(np.uint32)

        # (R+G* 256 + B * 256*256) / (256*256*256 - 1)
        # in meters = 1000 * normalized
        # note that the data is returned in bgr order
        normalized = (
            depth[..., 2] + depth[..., 1] * 256 + depth[..., 0] * 256 * 256
        ) / (256 * 256 * 256 - 1)

        in_meters = 1000 * normalized
        data["depth"] = in_meters

        return data


class SemanticSegmentationCamera(HoloOceanSensor):
    """
    Captures agent's view.

    The default capture resolution is 256x256x256x4, corresponding to the RGBA channels.
    The resolution can be increased, but will significantly impact performance.

    **Configuration**

    The ``configuration`` block (see :ref:`configuration-block`) accepts the following
    options:

    - ``CaptureWidth``: Width of captured image
    - ``CaptureHeight``: Height of captured image

    """

    sensor_type = "SemanticSegmentationCamera"

    def __init__(
        self,
        client,
        agent_name,
        agent_type,
        name="SemanticSegmentationCamera",
        config=None,
    ):
        self.config = {} if config is None else config

        width = 256
        height = 256

        if "CaptureHeight" in self.config:
            height = self.config["CaptureHeight"]

        if "CaptureWidth" in self.config:
            width = self.config["CaptureWidth"]

        self.shape = (height, width, 4)

        super(SemanticSegmentationCamera, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )

    @property
    def dtype(self):
        return np.uint8

    @property
    def data_shape(self):
        return self.shape

    def set_ticks_per_capture(self, ticks_per_capture):
        """Sets this SemanticSegmentationCamera to capture a new frame every ticks_per_capture.

        The sensor's image will remain unchanged between captures.

        This method must be called after every call to env.reset.

        Args:
            ticks_per_capture (:obj:`int`): The amount of ticks to wait between camera captures.
        """
        if not isinstance(ticks_per_capture, int) or ticks_per_capture < 1:
            raise HoloOceanConfigurationException(
                "Invalid ticks_per_capture value " + str(ticks_per_capture)
            )

        command_to_send = RGBCameraRateCommand(
            self.agent_name, self.name, ticks_per_capture
        )
        self._client.command_center.enqueue_command(command_to_send)
        self.tick_every = ticks_per_capture


class RaycastLidar(HoloOceanSensor):
    """Runs Agent's Lidar

    Returns a 2D numpy array of shape ``[num_points, 5]`` where the rows contain:

    - ``x, y, z``: 3D coordinates of the point in the world in meters (see :ref:`coordinate-system`)
    - ``intensity``: Intensity of the point (a float between 0 and 1)
    - ``ring``: Ring index or channel of the point (0 to number of channels-1)

    **Configuration**

    The ``configuration`` block (see :ref:`configuration-block`) accepts the following
    options:

    - ``Channels`` (int): Number of lasers (default: 32)
    - ``Range`` (float): How far each of the lasers can go in meters (default: 500.0)
    - ``PointsPerSecond`` (int): Number of points per second (default: 56000)
    - ``RotationFrequency`` (float): Lidar rotation frequency (default: 10.0)
    - ``UpperFovLimit`` (float): Upper laser angle in degrees, counts from horizontal, positive values mean above horizontal line (default: 10.0)
    - ``LowerFovLimit`` (float): Lower laser angle in degrees, counts from horizontal, negative values mean below horizontal line (default: -30.0)
    - ``HorizontalFov`` (float): Horizontal field of view in degrees (default: 360.0)
    - ``AtmospAttenRate`` (float): Atmospheric attenuation rate in m^-1. Used to calculate atmospheric effects on intensity based on the equation I = e^(-AtmospAttenRate * d) (default: 0.4)
    - ``RandomSeed`` (int): Random seed for noise/drop-off generation (default: 0)
    - ``DropOffGenRate`` (float): General drop off rate (default: 0.45)
    - ``DropOffIntensityLimit`` (float): Intensity value below which intensity-based-drop-off starts. Between 0 and 1 (default: 0.8)
    - ``DropOffAtZeroIntensity`` (float): Drop-off rate at zero intensity. Between 0 and 1 (default: 0.4)
    - ``ShowDebugPoints`` (bool): Whether to show debug points of laser hits in simulator (default: false)
    - ``NoiseStdDev`` (float): Standard deviation of the zero mean gaussian noise applied to each point in m (default: 0)
    - ``SaveWaterPoints`` (bool): Whether to save points that hit water. If true, water points are saved and also show up in debug points (default: false)
    """

    sensor_type = "RaycastLidar"

    def __init__(
        self, client, agent_name, agent_type, name="RaycastLidar", config=None
    ):
        self.config = {} if config is None else config

        self.numcomponents = 5  # x, y, z, intensity, ring
        if self.config.get("PointsPerSecond") and self.config.get("RotationFrequency"):
            self.shape = [
                int(
                    1.5
                    * self.numcomponents
                    * self.config["PointsPerSecond"]
                    / self.config["RotationFrequency"]
                )
            ]
        else:
            self.shape = [
                int(1.5 * self.numcomponents * 56000 / 10.0)
            ]  # default values

        self.previous_frame = []

        super(RaycastLidar, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return self.shape

    @property
    def sensor_data(self):
        reshaped_data = np.reshape(self._sensor_data_buffer, (-1, self.numcomponents))
        num_points = int(reshaped_data[0][0])
        return reshaped_data[1 : num_points + 1, :]  # +1 to include last point

    def set_ticks_per_capture(self, ticks_per_capture):
        """Sets this RaycastLidar to capture a new frame every ticks_per_capture.

        The sensor's image will remain unchanged between captures.

        This method must be called after every call to env.reset.

        Args:
            ticks_per_capture (:obj:`int`): The amount of ticks to wait between camera captures.
        """
        print("Setting ticks per capture for RaycastLidar to: ", ticks_per_capture)

        if not isinstance(ticks_per_capture, int) or ticks_per_capture < 1:
            raise HoloOceanConfigurationException(
                "Invalid ticks_per_capture value " + str(ticks_per_capture)
            )

        command_to_send = RaycastLidarRateCommand(
            self.agent_name, self.name, ticks_per_capture
        )
        self._client.command_center.enqueue_command(command_to_send)
        self.tick_every = ticks_per_capture


class RaycastSemanticLidar(HoloOceanSensor):
    """Runs Agent's Semantic Lidar

    Returns a 2D numpy array of shape ``[num_points, 7]`` where the rows contain:

    - ``x, y, z``: 3D coordinates of the point in the world in meters (see :ref:`coordinate-system`)
    - ``intensity``: Intensity of the point (a float between 0 and 1)
    - ``ring``: Ring index or channel of the point (0 to Channels-1)
    - ``objectID``: ID of the object the point belongs to (int)
    - ``objectTag``: Tag of the object the point belongs to (int)

    **Configuration**

    The ``configuration`` block (see :ref:`configuration-block`) accepts the following
    options:


    - ``Channels`` (int): Number of lasers (default: 32)
    - ``Range`` (float): How far each of the lasers can go in meters (default: 500.0)
    - ``PointsPerSecond`` (int): Number of points per second (default: 56000)
    - ``RotationFrequency`` (float): Lidar rotation frequency (default: 10.0)
    - ``UpperFovLimit`` (float): Upper laser angle in degrees, counts from horizontal, positive values mean above horizontal line (default: 10.0)
    - ``LowerFovLimit`` (float): Lower laser angle in degrees, counts from horizontal, negative values mean below horizontal line (default: -30.0)
    - ``HorizontalFov`` (float): Horizontal field of view (default: 360.0)
    - ``AtmospAttenRate`` (float): Atmospheric attenuation rate in m^-1. Used to calculate atmospheric effects on intensity based on the equation I = e^(-AtmospAttenRate * d) (default: 0.4)
    - ``RandomSeed`` (int): Random seed for noise/drop-off generation (default: 0)
    - ``DropOffGenRate`` (float): General drop off rate (default: 0.45)
    - ``DropOffIntensityLimit`` (float): Intensity value below which intensity-based-drop-off starts. Between 0 and 1 (default: 0.8)
    - ``DropOffAtZeroIntensity`` (float): Drop-off rate at zero intensity. Between 0 and 1 (default: 0.4)
    - ``ShowDebugPoints`` (bool): Whether to show debug points of laser hits in simulator (default: false)
    - ``NoiseStdDev`` (float): Standard deviation of the zero mean gaussian noise applied to each point in meters (default: 0)
    - ``SaveWaterPoints`` (bool): Whether to save points that hit water. If true, water points are saved and also show up in debug points (default: false)
    """

    sensor_type = "RaycastSemanticLidar"

    def __init__(
        self,
        client,
        agent_name,
        agent_type,
        name="RaycastSemanticLidar",
        config=None,
    ):
        self.config = {} if config is None else config

        self.numcomponents = 7  # x, y, z, intensity, ring, objectID, objectTag
        if self.config.get("PointsPerSecond") and self.config.get("RotationFrequency"):
            self.shape = [
                int(
                    1.5
                    * self.numcomponents
                    * self.config["PointsPerSecond"]
                    / self.config["RotationFrequency"]
                )
            ]
        else:
            self.shape = [
                int(1.5 * self.numcomponents * 56000 / 10.0)
            ]  # default values

        self.previous_frame = []

        super(RaycastSemanticLidar, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return self.shape

    @property
    def sensor_data(self):
        reshaped_data = np.reshape(self._sensor_data_buffer, (-1, self.numcomponents))
        num_points = int(reshaped_data[0][0])
        return reshaped_data[1 : num_points + 1, :]  # +1 to include last point

    def set_ticks_per_capture(self, ticks_per_capture):
        """Sets this RaycastSemanticLidar to capture a new frame every ticks_per_capture.

        The sensor's image will remain unchanged between captures.

        This method must be called after every call to env.reset.

        Args:
            ticks_per_capture (:obj:`int`): The amount of ticks to wait between camera captures.
        """
        if not isinstance(ticks_per_capture, int) or ticks_per_capture < 1:
            raise HoloOceanConfigurationException(
                "Invalid ticks_per_capture value " + str(ticks_per_capture)
            )

        command_to_send = RaycastLidarRateCommand(
            self.agent_name, self.name, ticks_per_capture
        )
        self._client.command_center.enqueue_command(command_to_send)
        self.tick_every = ticks_per_capture


class BSTSensor(HoloOceanSensor):
    """Biomass, Salinity, Temperature Sensor

    Gets the biomass, salinity, and temperature values at the agent's location.
    Returns values as [biomass, salinity, temperature].
    """

    sensor_type = "BSTSensor"

    def __init__(self, client, agent_name, agent_type, name="BSTSensor", config=None):
        self.config = {} if config is None else config

        # Initialize biomass configuration
        self.biomass = {
            "config": {
                "max_biomass": 1.0,
                "max_concentration_depth": 100.0,
                "biomass_attenuation_exponent": 0.858,
                "biomass_clusters": [],
            },
            "biomass_function": self.config.get("biomass_function", None),
        }
        self.biomass["config"].update(
            {k: v for k, v in self.config.items() if k in self.biomass["config"]}
        )

        # Initialize salinity configuration
        self.salinity = {
            "config": {
                "surface_psu": 33,
                "deep_psu": 34.5,
                "halocline_depth": 100,
                "halocline_thickness": 20,
                "salinity_clusters": [],
            },
            "salinity_function": self.config.get("salinity_function", None),
        }
        self.salinity["config"].update(
            {k: v for k, v in self.config.items() if k in self.salinity["config"]}
        )

        # Initialize temperature configuration
        self.temperature = {
            "config": {
                "surface_temp": 23,
                "deep_temp": 4,
                "thermocline_depth": 100,
                "thermocline_thickness": 20,
                "temperature_clusters": [],
            },
            "temperature_function": self.config.get("temperature_function", None),
        }
        self.temperature["config"].update(
            {k: v for k, v in self.config.items() if k in self.temperature["config"]}
        )

        # Grab statistic ranges from config
        self.biomass_range = self.config.get("biomass_range", (0, 3))
        self.salinity_range = self.config.get("salinity_range", (32.8, 34))
        self.temperature_range = self.config.get("temperature_range", (4, 25))

        super(BSTSensor, self).__init__(
            client, agent_name, agent_type, name=name, config=config
        )

    @staticmethod
    def temperature_model(**args):
        """Calculate temperature based on depth and thermal clusters

        Possible Arguments:
        surface_temp (:obj:`float`): The temperature at the very surface in celsius.
        deep_temp (:obj:`float`): The temperature that is approached as depth increases.
        thermocline_depth (:obj:`float`): The center point where the thermocline occurs (sharp change in temperature).
        thermocline_thickness (:obj:`float`): How much depth the thermocline spans across.

        Equation:

        .. math::

            base_temp = surface_temp +
                        \\frac{deep_temp - surface_temp}
                                {1 + e^{\\left(-\\frac{depth - thermocline_depth}
                                                    {thermocline_thickness}\\right)}}
        """
        location = np.array(args.get("location", [0, 0, 0]))

        # Ensure location is 2D array for consistent processing
        if location.ndim == 1:
            location = location[np.newaxis, :]  # Convert (3,) to (1, 3)
            single_point = True
        else:
            single_point = False

        depth = np.maximum(-location[:, 2], 0)  # Ensure positive depth

        # Get parameters
        surface_temp = args.get("surface_temp", 23)
        deep_temp = args.get("deep_temp", 4)
        thermocline_depth = args.get("thermocline_depth", 100)
        thermocline_thickness = args.get("thermocline_thickness", 20)
        temperature_clusters = args.get("temperature_clusters", [])

        # Calculate base temperature with thermocline
        base_temp = surface_temp + (deep_temp - surface_temp) / (
            1 + np.exp(-(depth - thermocline_depth) / thermocline_thickness)
        )

        # Initialize influence array with same shape as base_temp
        influence = np.zeros_like(base_temp, dtype=np.float64)

        # Add cluster influences
        for cluster in temperature_clusters:
            try:
                pos = np.array(cluster["position"])
                strength = float(cluster.get("strength", 0))
                falloff = float(cluster.get("falloff", 10))

                if falloff <= 0:
                    continue

                # Calculate distances
                dists = np.linalg.norm(location - pos, axis=1)

                # Calculate influence with proper broadcasting
                cluster_influence = strength * np.exp(-dists / falloff)

                # Ensure shapes match before addition
                if cluster_influence.shape == influence.shape:
                    influence += cluster_influence
                else:
                    # Handle broadcasting issues
                    influence = influence + cluster_influence

            except Exception as e:
                print(f"Warning: Error processing thermal cluster: {e}")
                continue

        result = base_temp + influence

        # Set values above surface (z > 0) to zero
        result[location[:, 2] > 0] = 0.0

        # Return scalar if input was single point
        if single_point:
            return float(result[0])
        return result

    @staticmethod
    def salinity_model(**args):
        """Calculate salinity based on depth and halocline clusters

        Possible Arguments:
        surface_psu (:obj:`float`): The practical salinity unit at the surface of the water.
        deep_psu (:obj:`float`): The practical salinity unit approached as depth increases.
        halocline_depth (:obj:`float`): The center point where the halocline occurs (rapid salinity change).
        halocline_thickness (:obj:`float`): The depth that the halocline spans across.

        Equation:

        .. math::

            \\text{base_salinity} = \\text{surface_psu} +
                                    \\frac{\\text{deep_psu} - \\text{surface_psu}}
                                        {1 + e^{\\left(-\\frac{\\text{depth} - \\text{halocline_depth}}
                                                            {\\text{halocline_thickness}}\\right)}}
        """
        location = np.array(args.get("location", [0, 0, 0]))

        # Ensure location is 2D array for consistent processing
        if location.ndim == 1:
            location = location[np.newaxis, :]
            single_point = True
        else:
            single_point = False

        depth = np.maximum(-location[:, 2], 0)  # Ensure positive depth

        # Get parameters
        surface_psu = args.get("surface_psu", 33)
        deep_psu = args.get("deep_psu", 34.5)
        halocline_depth = args.get("halocline_depth", 100)
        halocline_thickness = args.get("halocline_thickness", 20)
        salinity_clusters = args.get("salinity_clusters", [])

        # Calculate base salinity with halocline
        base_salinity = surface_psu + (deep_psu - surface_psu) / (
            1 + np.exp(-(depth - halocline_depth) / halocline_thickness)
        )

        # Initialize influence array with same shape as base_salinity
        influence = np.zeros_like(base_salinity, dtype=np.float64)

        # Add cluster influences
        for cluster in salinity_clusters:
            try:
                pos = np.array(cluster["position"])
                strength = float(cluster.get("strength", 0))
                falloff = float(cluster.get("falloff", 10))

                if falloff <= 0:
                    continue

                # Calculate distances
                dists = np.linalg.norm(location - pos, axis=1)

                # Calculate influence with proper broadcasting
                cluster_influence = strength * np.exp(-dists / falloff)

                # Ensure shapes match before addition
                if cluster_influence.shape == influence.shape:
                    influence += cluster_influence
                else:
                    influence = influence + cluster_influence

            except Exception as e:
                print(f"Warning: Error processing salinity cluster: {e}")
                continue

        result = base_salinity + influence

        # Set values above surface (z > 0) to zero
        result[location[:, 2] > 0] = 0.0

        # Return scalar if input was single point
        if single_point:
            return float(result[0])
        return result

    @staticmethod
    def biomass_model(**args):
        """Calculate biomass with realistic subsurface maximum and biocline

        Possible Arguments:
        max_biomass (:obj:`float`): The peak biomass value across the model (kg/m^3).
        surface_biomass (:obj:`float`): The biomass level at surface level.
        peak_depth (:obj:`float`): The depth at which biomass peaks.
        biocline_sharpness (:obj:`float`): The degree of biomass drop off from the peak.
        photic_zone_depth (:obj:`float`): The depth at which the photic zone ends (biomass decline).
        deep_biomass (:obj:`float`): The biomass level approached as depth continues to increase.

        Equation:

        .. math::

            \\text{gaussian_component} = (\\text{max_biomass} - \\text{surface_biomass})
                                            \\cdot e^{\\left(-\\frac{(\\text{depth} - \\text{peak_depth})^2}
                                                                {2 \\cdot \\text{width_factor}^2}\\right)}

        .. math::

            \\text{photic_biomass} = \\text{surface_biomass} + \\text{gaussian_component}

        .. math::

            \\text{biocline_factor} = \\frac{1}{1 + e^{\\left(\\frac{\\text{depth} - \\text{photic_zone_depth}}
                                                                        {\\text{biocline_sharpness}}\\right)}}

        .. math::

            \\text{base_biomass} = \\text{photic_biomass} \\cdot \\text{biocline_factor}
                                    + \\text{deep_biomass} \\cdot (1 - \\text{biocline_factor})
        """
        location = np.array(args.get("location", [0, 0, 0]))
        # print(f"biomass_model: location shape: {location.shape}")  # Debug

        # Ensure location is 2D array for consistent processing
        if location.ndim == 1:
            location = location[np.newaxis, :]
            single_point = True
        else:
            single_point = False

        depth = np.maximum(
            -location[:, 2], 1e-3
        )  # Ensure positive depth, avoid division by zero

        # Get parameters - realistic photic zone biomass distribution
        max_biomass = args.get("max_biomass", 2.5)  # Peak biomass value
        peak_depth = args.get("peak_depth", 50.0)  # Subsurface chlorophyll maximum
        surface_biomass = args.get("surface_biomass", 1.2)  # Surface biomass level
        width_factor = args.get("width_factor", 25)  # Controls spread of the peak
        photic_zone_depth = args.get("photic_zone_depth", 200.0)  # End of photic zone
        biocline_sharpness = args.get(
            "biocline_sharpness", 20.0
        )  # Steepness of biocline drop
        deep_biomass = args.get("deep_biomass", 0.1)  # Minimal deep water biomass
        biomass_clusters = args.get("biomass_clusters", [])

        # Photic zone: Gaussian subsurface maximum
        gaussian_component = (max_biomass - surface_biomass) * np.exp(
            -((depth - peak_depth) ** 2) / (2 * width_factor**2)
        )
        photic_biomass = surface_biomass + gaussian_component

        # Biocline: Sharp transition at photic zone boundary using sigmoid
        biocline_factor = 1 / (
            1 + np.exp((depth - photic_zone_depth) / biocline_sharpness)
        )

        # Deep water: Minimal biomass in aphotic zone
        base_biomass = photic_biomass * biocline_factor + deep_biomass * (
            1 - biocline_factor
        )

        # Initialize influence array with same shape as base_biomass
        influence = np.zeros_like(base_biomass, dtype=np.float64)

        # Add cluster influences
        for cluster in biomass_clusters:
            try:
                # print("cluster detected")
                pos = np.array(cluster["position"])
                strength = float(cluster.get("strength", 0))
                falloff = float(cluster.get("falloff", 10))

                if falloff <= 0:
                    continue

                # Calculate distances
                dists = np.linalg.norm(location - pos, axis=1)

                # Calculate influence with proper broadcasting
                cluster_influence = strength * np.exp(-dists / falloff)

                # Ensure shapes match before addition
                if cluster_influence.shape == influence.shape:
                    influence += cluster_influence
                else:
                    influence = influence + cluster_influence

            except Exception as e:
                print(f"Warning: Error processing biomass cluster: {e}")
                continue

        result = base_biomass + influence

        # Set values above surface (z > 0) to zero
        result[location[:, 2] > 0] = 0.0

        # Return scalar if input was single point
        if single_point:
            return float(result[0])
        return result

    @property
    def sensor_data(self):
        """Get the sensor data buffer

        Returns:
            :obj:`np.ndarray` of size :obj:`self.data_shape`: Current sensor data
            [biomass, salinity, temperature]
        """
        try:
            location = self._sensor_data_buffer

            # Ensure location is valid
            if location is None or len(location) < 3:
                print(f"Warning: Invalid location data: {location}")
                return np.array([0.0, 35.0, 20.0], dtype=np.float32)

            # Update configurations with current location
            self.biomass["config"]["location"] = location
            self.salinity["config"]["location"] = location
            self.temperature["config"]["location"] = location

            # Calculate biomass
            try:
                if self.biomass["biomass_function"]:
                    bio_data = self.biomass["biomass_function"](
                        **self.biomass["config"]
                    )
                else:
                    bio_data = self.biomass_model(**self.biomass["config"])
                bio_data = (
                    float(bio_data) if np.isscalar(bio_data) else float(bio_data[0])
                )
            except Exception as e:
                print(f"Error calculating biomass: {e}")
                bio_data = 0.0

            # Calculate salinity
            try:
                if self.salinity["salinity_function"]:
                    salinity_data = self.salinity["salinity_function"](
                        **self.salinity["config"]
                    )
                else:
                    salinity_data = self.salinity_model(**self.salinity["config"])
                salinity_data = (
                    float(salinity_data)
                    if np.isscalar(salinity_data)
                    else float(salinity_data[0])
                )
            except Exception as e:
                print(f"Error calculating salinity: {e}")
                salinity_data = 35.0

            # Calculate temperature
            try:
                if self.temperature["temperature_function"]:
                    temp_data = self.temperature["temperature_function"](
                        **self.temperature["config"]
                    )
                else:
                    temp_data = self.temperature_model(**self.temperature["config"])
                temp_data = (
                    float(temp_data) if np.isscalar(temp_data) else float(temp_data[0])
                )
            except Exception as e:
                print(f"Error calculating temperature: {e}")
                temp_data = 20.0

            sensor_data = np.array(
                [bio_data, salinity_data, temp_data], dtype=np.float32
            )
            return sensor_data

        except Exception as e:
            print(f"Critical error in BSTSensor.sensor_data: {e}")
            return np.array([0.0, 35.0, 20.0], dtype=np.float32)

    @property
    def dtype(self):
        return np.float32

    @property
    def data_shape(self):
        return [3]


######################################################################################
class SensorDefinition:
    """A class for new sensors and their parameters, to be used for adding new sensors.

    Args:
        agent_name (:obj:`str`): The name of the parent agent.
        agent_type (:obj:`str`): The type of the parent agent
        sensor_name (:obj:`str`): The name of the sensor.
        sensor_type (:obj:`str` or :class:`HoloOceanSensor`): The type of the sensor.
        socket (:obj:`str`, optional): The name of the socket to attach sensor to.
        location (Tuple of :obj:`float`, optional): ``[x, y, z]`` coordinates to place sensor
            relative to agent (or socket) (see :ref:`coordinate-system`).
        rotation (Tuple of :obj:`float`, optional): ``[roll, pitch, yaw]`` to rotate sensor
            relative to agent (see :ref:`rotations`)
        config (:obj:`dict`): Configuration dictionary for the sensor, to pass to engine
    """

    _sensor_keys_ = {
        "RGBCamera": RGBCamera,
        "CameraSensor": CameraSensor,
        "DepthCamera": DepthCamera,
        "SemanticSegmentationCamera": SemanticSegmentationCamera,
        "DistanceTask": DistanceTask,
        "LocationTask": LocationTask,
        "FollowTask": FollowTask,
        "AvoidTask": AvoidTask,
        "CupGameTask": CupGameTask,
        "CleanUpTask": CleanUpTask,
        "ViewportCapture": ViewportCapture,
        "OrientationSensor": OrientationSensor,
        "IMUSensor": IMUSensor,
        "JointRotationSensor": JointRotationSensor,
        "RelativeSkeletalPositionSensor": RelativeSkeletalPositionSensor,
        "LocationSensor": LocationSensor,
        "RotationSensor": RotationSensor,
        "VelocitySensor": VelocitySensor,
        "DynamicsSensor": DynamicsSensor,
        "PressureSensor": PressureSensor,
        "CollisionSensor": CollisionSensor,
        "RangeFinderSensor": RangeFinderSensor,
        "WorldNumSensor": WorldNumSensor,
        "BallLocationSensor": BallLocationSensor,
        "AbuseSensor": AbuseSensor,
        "DVLSensor": DVLSensor,
        "PoseSensor": PoseSensor,
        "AcousticBeaconSensor": AcousticBeaconSensor,
        "DepthSensor": DepthSensor,
        "OpticalModemSensor": OpticalModemSensor,
        "ImagingSonar": ImagingSonar,
        "RaycastImagingSonar": RaycastImagingSonar,
        "SidescanSonar": SidescanSonar,
        "RaycastSidescanSonar": RaycastSidescanSonar,
        "ProfilingSonar": ProfilingSonar,
        "RaycastProfilingSonar": RaycastProfilingSonar,
        "GPSSensor": GPSSensor,
        "MagnetometerSensor": MagnetometerSensor,
        "SinglebeamSonar": SinglebeamSonar,
        "RaycastSinglebeamSonar": RaycastSinglebeamSonar,
        "SemanticRaycastSinglebeamSonar": SemanticRaycastSinglebeamSonar,
        "RaycastLidar": RaycastLidar,
        "RaycastSemanticLidar": RaycastSemanticLidar,
        "BSTSensor": BSTSensor,
        "GPUSidescanSonar": GPUSidescanSonar,
        "GPUSinglebeamSonar": GPUSinglebeamSonar,
        "GPUImagingSonar": GPUImagingSonar,
        "GPUProfilingSonar": GPUProfilingSonar,
    }

    # Sensors that need timeout turned off
    _sonar_sensors = [
        "ImagingSonar",
        "RaycastImagingSonar",
        "GPUImagingSonar",
        "ProfilingSonar",
        "RaycastProfilingSonar",
        "GPUProfilingSonar",
        "SidescanSonar",
        "RaycastSidescanSonar",
        "GPUSidescanSonar",
        "SinglebeamSonar",
        "RaycastSinglebeamSonar",
        "GPUSinglebeamSonar",
        "SemanticRaycastSinglebeamSonar",
    ]

    # Sensors that are ticked at their rate on the C++ too
    # Generally sensors with a heavy computational cost
    _heavy_sensors = _sonar_sensors + [
        "RGBCamera",
        "RaycastLidar",
        "RaycastSemanticLidar",
    ]

    def get_config_json_string(self):
        """Gets the configuration dictionary as a string ready for transport

        Returns:
            (:obj:`str`): The configuration as an escaped json string

        """
        param_str = json.dumps(self.config)
        # Prepare configuration string for transport to the engine
        param_str = param_str.replace('"', '\\"')
        return param_str

    def __init__(
        self,
        agent_name,
        agent_type,
        sensor_name,
        sensor_type,
        socket="",
        location=(0, 0, 0),
        rotation=(0, 0, 0),
        config=None,
        existing=False,
        lcm_channel=None,
        tick_every=None,
    ):
        self.agent_name = agent_name
        self.agent_type = agent_type
        self.sensor_name = sensor_name

        if isinstance(sensor_type, str):
            self.type = SensorDefinition._sensor_keys_[sensor_type]
        else:
            self.type = sensor_type

        self.socket = socket
        self.location = location
        self.rotation = rotation
        self.config = self.type.default_config if config is None else config
        # Somewhat hacky way to get computationally heavy sensors lined up with python rate
        if sensor_type in SensorDefinition._heavy_sensors:
            self.config["TicksPerCapture"] = tick_every
        self.existing = existing

        if lcm_channel is not None:
            self.lcm_msg = SensorData(sensor_type, lcm_channel)
        else:
            self.lcm_msg = None
        self.tick_every = tick_every


class SensorFactory:
    """Given a sensor definition, constructs the appropriate HoloOceanSensor object."""

    @staticmethod
    def _default_name(sensor_class):
        return sensor_class.sensor_type

    @staticmethod
    def build_sensor(client, sensor_def):
        """Constructs a given sensor associated with client

        Args:
            client (:obj:`str`): Name of the agent this sensor is attached to
            sensor_def (:class:`SensorDefinition`): Sensor definition to construct

        Returns:

        """
        if sensor_def.sensor_name is None:
            sensor_def.sensor_name = SensorFactory._default_name(sensor_def.type)

        result = sensor_def.type(
            client,
            sensor_def.agent_name,
            sensor_def.agent_type,
            sensor_def.sensor_name,
            config=sensor_def.config,
        )

        # TODO: Make this part of the constructors rather than hacking it on
        # Wanted to make sure this is what we want before making large changes
        result.lcm_msg = sensor_def.lcm_msg
        result.tick_every = sensor_def.tick_every
        result.tick_count = sensor_def.tick_every

        return result
