"""D405 left-RGB/registered-depth geometric proxy with seeded declared noise."""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parent
SPEC=json.loads((ROOT/'d405_spec.json').read_text(encoding='utf-8'))
WIDTH,HEIGHT=SPEC['official']['selected_resolution']
HFOV,VFOV=SPEC['official']['nominal_left_fov_deg']
K=np.array([[WIDTH/(2*np.tan(np.radians(HFOV)/2)),0,(WIDTH-1)/2],[0,HEIGHT/(2*np.tan(np.radians(VFOV)/2)),(HEIGHT-1)/2],[0,0,1.]])
BASELINE=SPEC['official']['baseline_m']

class D405DepthProxy:
    def __init__(self,seed=0,noise=None):
        self.p=SPEC['simulation'];self.noise=self.p['noise_enabled'] if noise is None else noise;self.rng=np.random.default_rng(int(seed)+405150)
        self.fixed=self.rng.normal(0,self.p['fixed_pattern_disparity_sigma_px'],(HEIGHT,WIDTH)) if self.noise else np.zeros((HEIGHT,WIDTH))
        self.scale_bias=float(self.rng.uniform(-self.p['per_trial_depth_scale_bias_limit'],self.p['per_trial_depth_scale_bias_limit'])) if self.noise else 0.
        self.y,self.x=np.indices((HEIGHT,WIDTH));self.frames=0;self.valid_sum=0.;self.stereo_loss_sum=0.

    def apply(self,left,right):
        z=np.asarray(left,dtype=np.float64);minimum,maximum=self.p['depth_working_range_m'];valid=np.isfinite(z)&(z>=minimum)&(z<=maximum)
        disparity=K[0,0]*BASELINE/np.maximum(np.nan_to_num(z,nan=1.,posinf=1.),1e-6);xr=np.rint(self.x-disparity).astype(np.int32);inside=(xr>=0)&(xr<WIDTH)
        zr=right[self.y,np.clip(xr,0,WIDTH-1)];matched=inside&np.isfinite(zr)&(np.abs(zr-z)<=self.p['right_depth_consistency_tolerance_m'])
        stereo_lost=valid&~matched;valid &= matched
        if self.noise:
            disparity=disparity+self.fixed+self.rng.normal(0,self.p['temporal_disparity_sigma_px'],z.shape)
        quantum=self.p['disparity_quantum_px'];disparity=np.rint(disparity/quantum)*quantum
        observed=K[0,0]*BASELINE/np.maximum(disparity,1e-6)*(1+self.scale_bias);unit=self.p['depth_output_unit_m'];observed=np.rint(observed/unit)*unit
        if self.noise:valid &= self.rng.random(z.shape)>=self.p['random_dropout_probability']
        valid &= (observed>=minimum)&(observed<=maximum)&(disparity>0)
        depth=np.where(valid,observed,np.nan).astype(np.float32);self.frames+=1;self.valid_sum+=float(valid.mean());self.stereo_loss_sum+=float(stereo_lost.mean());return depth

    def metadata(self):
        return dict(camera='D405',resolution=[WIDTH,HEIGHT],supported_camera_fps=60,control_hz=20,processed_every_n_camera_frames=3,baseline_m=BASELINE,noise_enabled=self.noise,
            assumed_depth_scale_bias=self.scale_bias,sampled_frames=self.frames,mean_valid_image_fraction=self.valid_sum/max(self.frames,1),mean_stereo_rejected_fraction=self.stereo_loss_sum/max(self.frames,1),
            definition='Two rendered camera depth maps enforce stereo overlap; range filter, disparity quantization and declared synthetic noise. Not firmware stereo matching.')
