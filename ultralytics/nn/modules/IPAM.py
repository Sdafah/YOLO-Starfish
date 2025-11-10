import torch
import torch.nn as nn
import torch.nn.functional as F

import tensorflow as tf
import cv2

import numpy as np
import time
import math

__all__ = (
    "IPAM",
    "IPAM_CatOrigin",
)

# -----Filter相关的基础函数------
def rgb2lum(image):
    image = 0.27 * image[:, :, :, 0] + 0.67 * image[:, :, :,
                                              1] + 0.06 * image[:, :, :, 2]
    return image[:, :, :, None]

def tanh01(x):
    # return tf.tanh(x) * 0.5 + 0.5
    return torch.tanh(x) * 0.5 + 0.5

def tanh_range(l, r, initial=None):
    def get_activation(left, right, initial):
        def activation(x):
            if initial is not None:
                bias = math.atanh(2 * (initial - left) / (right - left) - 1)
            else:
                bias = 0
            return tanh01(x + bias) * (right - left) + left

        return activation

    return get_activation(l, r, initial)

def lerp(a, b, l):
    return (1 - l) * a + l * b


# ### IA-Seg里面所有的Filter相关的基础函数（除去上面四个已有的）

def make_image_grid(images, per_row=8, padding=2):
  npad = ((0, 0), (padding, padding), (padding, padding), (0, 0))
  images = np.pad(images, pad_width=npad, mode='constant', constant_values=1.0)
  assert images.shape[0] % per_row == 0
  num_rows = images.shape[0] // per_row
  image_rows = []
  for i in range(num_rows):
    image_rows.append(np.hstack(images[i * per_row:(i + 1) * per_row]))
  return np.vstack(image_rows)


def get_image_center(image):
  if image.shape[0] > image.shape[1]:
    start = (image.shape[0] - image.shape[1]) // 2
    image = image[start:start + image.shape[1], :]

  if image.shape[1] > image.shape[0]:
    start = (image.shape[1] - image.shape[0]) // 2
    image = image[:, start:start + image.shape[0]]
  return image


def rotate_image(image, angle):
  """
    Rotates an OpenCV 2 / NumPy image about it's centre by the given angle
    (in degrees). The returned image will be large enough to hold the entire
    new image, with a black background
    """

  # Get the image size
  # No that's not an error - NumPy stores image matricies backwards
  image_size = (image.shape[1], image.shape[0])
  image_center = tuple(np.array(image_size) // 2)

  # Convert the OpenCV 3x2 rotation matrix to 3x3
  rot_mat = np.vstack(
      [cv2.getRotationMatrix2D(image_center, angle, 1.0), [0, 0, 1]])

  rot_mat_notranslate = np.matrix(rot_mat[0:2, 0:2])

  # Shorthand for below calcs
  image_w2 = image_size[0] * 0.5
  image_h2 = image_size[1] * 0.5

  # Obtain the rotated coordinates of the image corners
  rotated_coords = [
      (np.array([-image_w2, image_h2]) * rot_mat_notranslate).A[0],
      (np.array([image_w2, image_h2]) * rot_mat_notranslate).A[0],
      (np.array([-image_w2, -image_h2]) * rot_mat_notranslate).A[0],
      (np.array([image_w2, -image_h2]) * rot_mat_notranslate).A[0]
  ]

  # Find the size of the new image
  x_coords = [pt[0] for pt in rotated_coords]
  x_pos = [x for x in x_coords if x > 0]
  x_neg = [x for x in x_coords if x < 0]

  y_coords = [pt[1] for pt in rotated_coords]
  y_pos = [y for y in y_coords if y > 0]
  y_neg = [y for y in y_coords if y < 0]

  right_bound = max(x_pos)
  left_bound = min(x_neg)
  top_bound = max(y_pos)
  bot_bound = min(y_neg)

  new_w = int(abs(right_bound - left_bound))
  new_h = int(abs(top_bound - bot_bound))

  # We require a translation matrix to keep the image centred
  trans_mat = np.matrix([[1, 0, int(new_w * 0.5 - image_w2)],
                         [0, 1, int(new_h * 0.5 - image_h2)], [0, 0, 1]])

  # Compute the tranform for the combined rotation and translation
  affine_mat = (np.matrix(trans_mat) * np.matrix(rot_mat))[0:2, :]

  # Apply the transform
  result = cv2.warpAffine(
      image, affine_mat, (new_w, new_h), flags=cv2.INTER_LINEAR)

  return result


# def lrelu(x, leak=0.2, name="lrelu"):
#   with tf.variable_scope(name):
#     f1 = 0.5 * (1 + leak)
#     f2 = 0.5 * (1 - leak)
#     return f1 * x + f2 * abs(x)


# -----Filter的相关实现------
class Filter(nn.Module):

    def __init__(self, net, cfg):
        super(Filter, self).__init__()

        self.cfg = cfg
        self.num_filter_parameters = None
        self.short_name = None
        self.filter_parameters = None

    def get_short_name(self):
        assert self.short_name
        return self.short_name

    def get_num_filter_parameters(self):
        assert self.num_filter_parameters
        return self.num_filter_parameters

    def get_begin_filter_parameter(self):
        return self.begin_filter_parameter

    def extract_parameters(self, features):
        return features[:, self.get_begin_filter_parameter():(self.get_begin_filter_parameter() + self.get_num_filter_parameters())], \
            features[:,self.get_begin_filter_parameter():(self.get_begin_filter_parameter() + self.get_num_filter_parameters())]

    # Should be implemented in child classes
    def filter_param_regressor(self, features):
        assert False

    # Process the whole image, without masking
    # Should be implemented in child classes
    def process(self, img, param, defog, IcA):
        assert False

    def debug_info_batched(self):
        return False

    def no_high_res(self):
        return False

    # Apply the whole filter with masking
    def apply(self,
              img,
              img_features=None,
              defog_A=None,
              IcA=None,
              specified_parameter=None,
              high_res=None):
        assert (img_features is None) ^ (specified_parameter is None)
        if img_features is not None:
            filter_features, mask_parameters = self.extract_parameters(img_features)
            # print('filter_features', filter_features.shape)
            filter_parameters = self.filter_param_regressor(filter_features)
        else:
            assert not self.use_masking()
            filter_parameters = specified_parameter

        if high_res is not None:
            # working on high res...
            pass
        debug_info = {}
        # We only debug the first image of this batch
        if self.debug_info_batched():
            debug_info['filter_parameters'] = filter_parameters
        else:
            debug_info['filter_parameters'] = filter_parameters[0]
        # self.mask_parameters = mask_parameters
        # self.mask = self.get_mask(img, mask_parameters)
        # debug_info['mask'] = self.mask[0]
        # low_res_output = lerp(img, self.process(img, filter_parameters), self.mask)

        low_res_output = self.process(img, filter_parameters, defog_A, IcA)

        if high_res is not None:
            if self.no_high_res():
                high_res_output = high_res
            else:
                self.high_res_mask = self.get_mask(high_res, mask_parameters)
                # high_res_output = lerp(high_res,
                #                        self.process(high_res, filter_parameters, defog, IcA),
                #                        self.high_res_mask)
        else:
            high_res_output = None
        # return low_res_output, high_res_output, debug_info
        return low_res_output, filter_parameters

    def use_masking(self):
        return self.cfg.masking

    def get_num_mask_parameters(self):
        return 6

    # Input: no need for tanh or sigmoid
    # Closer to 1 values are applied by filter more strongly
    # no additional TF variables inside
    def get_mask(self, img, mask_parameters):
        if not self.use_masking():
            print('* Masking Disabled')
            return tf.ones(shape=(1, 1, 1, 1), dtype=tf.float32)
        else:
            print('* Masking Enabled')
        with tf.name_scope(name='mask'):
            # Six parameters for one filter
            filter_input_range = 5
            assert mask_parameters.shape[1] == self.get_num_mask_parameters()
            mask_parameters = tanh_range(
                l=-filter_input_range, r=filter_input_range,
                initial=0)(mask_parameters)
            size = list(map(int, img.shape[1:3]))
            grid = np.zeros(shape=[1] + size + [2], dtype=np.float32)

            shorter_edge = min(size[0], size[1])
            for i in range(size[0]):
                for j in range(size[1]):
                    grid[0, i, j,
                    0] = (i + (shorter_edge - size[0]) / 2.0) / shorter_edge - 0.5
                    grid[0, i, j,
                    1] = (j + (shorter_edge - size[1]) / 2.0) / shorter_edge - 0.5
            grid = tf.constant(grid)
            # Ax + By + C * L + D
            inp = grid[:, :, :, 0, None] * mask_parameters[:, None, None, 0, None] + \
                  grid[:, :, :, 1, None] * mask_parameters[:, None, None, 1, None] + \
                  mask_parameters[:, None, None, 2, None] * (rgb2lum(img) - 0.5) + \
                  mask_parameters[:, None, None, 3, None] * 2
            # Sharpness and inversion
            inp *= self.cfg.maximum_sharpness * mask_parameters[:, None, None, 4,
                                                None] / filter_input_range
            mask = tf.sigmoid(inp)
            # Strength
            mask = mask * (
                    mask_parameters[:, None, None, 5, None] / filter_input_range * 0.5 +
                    0.5) * (1 - self.cfg.minimum_strength) + self.cfg.minimum_strength
            print('mask', mask.shape)
        return mask

    # def visualize_filter(self, debug_info, canvas):
    #   # Visualize only the filter information
    #   assert False

    def visualize_mask(self, debug_info, res):
        return cv2.resize(
            debug_info['mask'] * np.ones((1, 1, 3), dtype=np.float32),
            dsize=res,
            interpolation=cv2.cv2.INTER_NEAREST)

    def draw_high_res_text(self, text, canvas):
        cv2.putText(
            canvas,
            text, (30, 128),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8, (0, 0, 0),
            thickness=5)
        return canvas


class ExposureFilter(Filter):

    def __init__(self, net, cfg):
        Filter.__init__(self, net, cfg)
        self.short_name = 'E'
        self.begin_filter_parameter = cfg.exposure_begin_param
        self.num_filter_parameters = 1

    def filter_param_regressor(self, features):  # param is in (-self.cfg.exposure_range, self.cfg.exposure_range)
        return tanh_range(
            -self.cfg.exposure_range, self.cfg.exposure_range, initial=0)(features)

    def process(self, img, param, defog, IcA):
        # print(self.short_name)
        return img * torch.exp(param * np.log(2))


class UsmFilter(Filter):  # Usm_param is in [Defog_range]

    def __init__(self, net, cfg):
        Filter.__init__(self, net, cfg)
        self.short_name = 'UF'
        self.begin_filter_parameter = cfg.usm_begin_param
        self.num_filter_parameters = 1

    def filter_param_regressor(self, features):
        return tanh_range(*self.cfg.usm_range)(features)

    def process(self, img, param, defog_A, IcA):
        # print(self.short_name)
        self.channels = 3
        kernel = [[0.00078633, 0.00655965, 0.01330373, 0.00655965, 0.00078633],
                  [0.00655965, 0.05472157, 0.11098164, 0.05472157, 0.00655965],
                  [0.01330373, 0.11098164, 0.22508352, 0.11098164, 0.01330373],
                  [0.00655965, 0.05472157, 0.11098164, 0.05472157, 0.00655965],
                  [0.00078633, 0.00655965, 0.01330373, 0.00655965, 0.00078633]]
        kernel = torch.FloatTensor(kernel).unsqueeze(0).unsqueeze(0)
        kernel = np.repeat(kernel, self.channels, axis=0)

        # print('      param:', param)

        kernel = kernel.to(img.device)
        # self.weight = nn.Parameter(data=kernel, requires_grad=False)
        # self.weight.to(device)

        output = F.conv2d(img, kernel, padding=2, groups=self.channels)

        img_out = (img - output) * param + img
        # img_out = (img - output) * torch.tensor(0.043).cuda() + img

        return img_out


class ContrastFilter(Filter):

    def __init__(self, net, cfg):
        Filter.__init__(self, net, cfg)
        self.short_name = 'Ct'
        self.begin_filter_parameter = cfg.contrast_begin_param

        self.num_filter_parameters = 1

    def filter_param_regressor(self, features):
        return tanh_range(*self.cfg.cont_range)(features)

    def process(self, img, param, defog, IcA):
        # print(self.short_name)
        # print('      param.shape:', param.shape)

        # luminance = torch.minimum(torch.maximum(rgb2lum(img), 0.0), 1.0)
        luminance = rgb2lum(img)
        zero = torch.zeros_like(luminance)
        one = torch.ones_like(luminance)

        luminance = torch.where(luminance < 0, zero, luminance)
        luminance = torch.where(luminance > 1, one, luminance)

        contrast_lum = -torch.cos(math.pi * luminance) * 0.5 + 0.5
        contrast_image = img / (luminance + 1e-6) * contrast_lum
        return lerp(img, contrast_image, param)
        # return lerp(img, contrast_image, torch.tensor(0.015).cuda())


class ToneFilter(Filter):

    def __init__(self, net, cfg):
        Filter.__init__(self, net, cfg)
        self.curve_steps = cfg.curve_steps
        self.short_name = 'T'
        self.begin_filter_parameter = cfg.tone_begin_param

        self.num_filter_parameters = cfg.curve_steps

    def filter_param_regressor(self, features):
        tone_curve = tanh_range(*self.cfg.tone_curve_range)(features)
        return tone_curve

    def process(self, img, param, defog, IcA):
        param = torch.unsqueeze(param, 3)
        # print('      param.shape:', param.shape)

        tone_curve = param
        tone_curve_sum = torch.sum(tone_curve, axis=1) + 1e-30
        # print('      tone_curve_sum.shape:', tone_curve_sum.shape)

        total_image = img * 0
        for i in range(self.cfg.curve_steps):
            # print(self.short_name)
            total_image += torch.clamp(img - 1.0 * i / self.cfg.curve_steps, 0, 1.0 / self.cfg.curve_steps) \
                           * param[:, i, :, :]
        total_image *= self.cfg.curve_steps / tone_curve_sum
        img = total_image
        return img


class GammaFilter(Filter):  # gamma_param is in [1/gamma_range, gamma_range]

    def __init__(self, net, cfg):
        Filter.__init__(self, net, cfg)
        self.short_name = 'G'
        self.begin_filter_parameter = cfg.gamma_begin_param
        self.num_filter_parameters = 1

    def filter_param_regressor(self, features):
        log_gamma_range = np.log(self.cfg.gamma_range)
        # return tf.exp(tanh_range(-log_gamma_range, log_gamma_range)(features))
        return torch.exp(tanh_range(-log_gamma_range, log_gamma_range)(features))

    def process(self, img, param, defog_A, IcA):
        # print(self.short_name)
        # print('      param:', param)

        # param_1 = param.repeat(1, 3)
        zero = torch.zeros_like(img) + 0.00001
        img = torch.where(img <= 0, zero, img)
        # print("GAMMMA", param)
        return torch.pow(img, param)

# ### IA-Seg里面所有的Filter（除去上面五个已有的）
# class UsmFilter_sigma(Filter):#Usm_param is in [Defog_range]
#
#   def __init__.py(self, net, cfg):
#     Filter.__init__.py(self, net, cfg)
#     self.short_name = 'UF'
#     self.begin_filter_parameter = cfg.usm_begin_param
#     self.num_filter_parameters = 1
#
#   def filter_param_regressor(self, features):
#     return tanh_range(*self.cfg.usm_range)(features)
#
#   def process(self, img, param, defog_A, IcA):
#     def make_gaussian_2d_kernel(sigma, dtype=tf.float32):
#       radius = 12
#       x = tf.cast(tf.range(-radius, radius + 1), dtype=dtype)
#       k = tf.exp(-0.5 * tf.square(x / sigma))
#       k = k / tf.reduce_sum(k)
#       return tf.expand_dims(k, 1) * k
#
#     kernel_i = make_gaussian_2d_kernel(param[:, None, None, :])
#     print('kernel_i.shape', kernel_i.shape)
#     kernel_i = tf.tile(kernel_i[:, :, tf.newaxis, tf.newaxis], [1, 1, 1, 1])
#
#     # outputs = []
#     # for channel_idx in range(3):
#     #     data_c = img[:, :, :, channel_idx:(channel_idx + 1)]
#     #     data_c = tf.nn.conv2d(data_c, kernel_i, [1, 1, 1, 1], 'SAME')
#     #     outputs.append(data_c)
#
#     pad_w = (25 - 1) // 2
#     padded = tf.pad(img, [[0, 0], [pad_w, pad_w], [pad_w, pad_w], [0, 0]], mode='REFLECT')
#     outputs = []
#     for channel_idx in range(3):
#         data_c = padded[:, :, :, channel_idx:(channel_idx + 1)]
#         data_c = tf.nn.conv2d(data_c, kernel_i, [1, 1, 1, 1], 'VALID')
#         outputs.append(data_c)
#
#     output = tf.concat(outputs, axis=3)
#     img_out = (img - output) * param[:, None, None, :] + img
#
#     return img_out
#
class DefogFilter(Filter):#Defog_param is in [Defog_range]

  def __init__(self, net, cfg):
    Filter.__init__(self, net, cfg)
    self.short_name = 'DF'
    self.begin_filter_parameter = cfg.defog_begin_param
    self.num_filter_parameters = 1

  def filter_param_regressor(self, features):
    return tanh_range(*self.cfg.defog_range)(features)

  def process(self, img, param, defog_A, IcA):

    tf.compat.v1.disable_eager_execution()
    defog_A = tf.compat.v1.placeholder(tf.float32, [None, 3], name='defog_A')
    IcA = tf.compat.v1.placeholder(tf.float32, [None, None, None, 1], name='IcA')

    print('      defog_A:', img.shape)
    print('      defog_A:', IcA.shape)
    print('      defog_A:', defog_A.shape)

    tx = 1 - param[:, None, None, :]*IcA
    # tx = 1 - 0.5*IcA

    tx_1 = tf.tile(tx, [1, 1, 1, 3])
    return (img - defog_A[:, None, None, :])/tf.maximum(tx_1, 0.01) + defog_A[:, None, None, :]


class ImprovedWhiteBalanceFilter(Filter):

  def __init__(self, net, cfg):
    Filter.__init__(self, net, cfg)
    self.short_name = 'W'
    self.channels = 3
    self.begin_filter_parameter = cfg.wb_begin_param
    self.num_filter_parameters = self.channels

  def filter_param_regressor(self, features):
    log_wb_range = 0.5
    mask = np.array(((0, 1, 1)), dtype=np.float32).reshape(1, 3)
    # mask = np.array(((1, 0, 1)), dtype=np.float32).reshape(1, 3)
    print(mask.shape)
    assert mask.shape == (1, 3)
    features = features * mask
    color_scaling = tf.exp(tanh_range(-log_wb_range, log_wb_range)(features))
    # There will be no division by zero here unless the WB range lower bound is 0
    # normalize by luminance
    color_scaling *= 1.0 / (
        1e-5 + 0.27 * color_scaling[:, 0] + 0.67 * color_scaling[:, 1] +
        0.06 * color_scaling[:, 2])[:, None]
    return color_scaling

  def process(self, img, param, defog, IcA):
    return img * param[:, None, None, :]
    # return img

  # def visualize_filter(self, debug_info, canvas):
  #   scaling = debug_info['filter_parameters']
  #   s = canvas.shape[0]
  #   cv2.rectangle(canvas, (int(s * 0.2), int(s * 0.4)), (int(s * 0.8), int(
  #       s * 0.6)), list(map(float, scaling)), cv2.FILLED)


class ColorFilter(Filter):

  def __init__(self, net, cfg):
    Filter.__init__(self, net, cfg)
    self.curve_steps = cfg.curve_steps
    self.channels = int(net.shape[3])
    self.short_name = 'C'
    self.begin_filter_parameter = cfg.color_begin_param

    self.num_filter_parameters = self.channels * cfg.curve_steps

  def filter_param_regressor(self, features):
    color_curve = tf.reshape(
        features, shape=(-1, self.channels,
                         self.cfg.curve_steps))[:, None, None, :]
    color_curve = tanh_range(
        *self.cfg.color_curve_range, initial=1)(color_curve)
    return color_curve

  def process(self, img, param, defog, IcA):
    color_curve = param
    # There will be no division by zero here unless the color filter range lower bound is 0
    color_curve_sum = tf.reduce_sum(param, axis=4) + 1e-30
    total_image = img * 0
    for i in range(self.cfg.curve_steps):
      total_image += tf.clip_by_value(img - 1.0 * i / self.cfg.curve_steps, 0, 1.0 / self.cfg.curve_steps) * \
                     color_curve[:, :, :, :, i]
    total_image *= self.cfg.curve_steps / color_curve_sum
    return total_image

  # def visualize_filter(self, debug_info, canvas):
  #   curve = debug_info['filter_parameters']
  #   height, width = canvas.shape[:2]
  #   for i in range(self.channels):
  #     values = np.array([0] + list(curve[0][0][i]))
  #     values /= sum(values) + 1e-30
  #     scale = 1
  #     values *= scale
  #     for j in range(0, self.cfg.curve_steps):
  #       values[j + 1] += values[j]
  #     for j in range(self.cfg.curve_steps):
  #       p1 = tuple(
  #           map(int, (width / self.cfg.curve_steps * j, height - 1 -
  #                     values[j] * height)))
  #       p2 = tuple(
  #           map(int, (width / self.cfg.curve_steps * (j + 1), height - 1 -
  #                     values[j + 1] * height)))
  #       color = []
  #       for t in range(self.channels):
  #         color.append(1 if t == i else 0)
  #       cv2.line(canvas, p1, p2, tuple(color), thickness=1)



class VignetFilter(Filter):

  def __init__(self, net, cfg):
    Filter.__init__(self, net, cfg)
    self.short_name = 'V'
    self.begin_filter_parameter = cfg.vignet_begin_param

    self.num_filter_parameters = 1

  def filter_param_regressor(self, features):
    return tf.sigmoid(features)

  def process(self, img, param):
    return img * 0  # + param[:, None, None, :]

  def get_num_mask_parameters(self):
    return 5

  # Input: no need for tanh or sigmoid
  # Closer to 1 values are applied by filter more strongly
  # no additional TF variables inside
  def get_mask(self, img, mask_parameters):
    with tf.name_scope(name='mask'):
      # Five parameters for one filter
      filter_input_range = 5
      assert mask_parameters.shape[1] == self.get_num_mask_parameters()
      mask_parameters = tanh_range(
          l=-filter_input_range, r=filter_input_range,
          initial=0)(mask_parameters)
      size = list(map(int, img.shape[1:3]))
      grid = np.zeros(shape=[1] + size + [2], dtype=np.float32)

      shorter_edge = min(size[0], size[1])
      for i in range(size[0]):
        for j in range(size[1]):
          grid[0, i, j,
               0] = (i + (shorter_edge - size[0]) / 2.0) / shorter_edge - 0.5
          grid[0, i, j,
               1] = (j + (shorter_edge - size[1]) / 2.0) / shorter_edge - 0.5
      grid = tf.constant(grid)
      # (Ax)^2 + (By)^2 + C
      inp = (grid[:, :, :, 0, None] * mask_parameters[:, None, None, 0, None]) ** 2 + \
            (grid[:, :, :, 1, None] * mask_parameters[:, None, None, 1, None]) ** 2 + \
            mask_parameters[:, None, None, 2, None] - filter_input_range
      # Sharpness and inversion
      inp *= self.cfg.maximum_sharpness * mask_parameters[:, None, None, 3,
                                                          None] / filter_input_range
      mask = tf.sigmoid(inp)
      # Strength
      mask *= mask_parameters[:, None, None, 4,
                              None] / filter_input_range * 0.5 + 0.5
      if not self.use_masking():
        print('* Masking Disabled')
        mask = mask * 0 + 1
      else:
        print('* Masking Enabled')
      print('mask', mask.shape)
    return mask

  # def visualize_filter(self, debug_info, canvas):
  #   brightness = float(debug_info['filter_parameters'][0])
  #   cv2.rectangle(canvas, (8, 40), (56, 52), (brightness, brightness,
  #                                             brightness), cv2.FILLED)



class WNBFilter(Filter):

  def __init__(self, net, cfg):
    Filter.__init__(self, net, cfg)
    self.short_name = 'BW'
    self.begin_filter_parameter = cfg.wnb_begin_param

    self.num_filter_parameters = 1

  def filter_param_regressor(self, features):
    return tf.sigmoid(features)

  def process(self, img, param, defog, IcA):
    luminance = rgb2lum(img)
    return lerp(img, luminance, param[:, :, None, None])

  # def visualize_filter(self, debug_info, canvas):
  #   exposure = debug_info['filter_parameters'][0]
  #   cv2.rectangle(canvas, (8, 40), (56, 52), (1, 1, 1), cv2.FILLED)
  #   cv2.putText(canvas, 'B&W%+.2f' % exposure, (8, 48),
  #               cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0))


class LevelFilter(Filter):

  def __init__(self, net, cfg):
    Filter.__init__(self, net, cfg)
    self.short_name = 'Le'
    self.begin_filter_parameter = cfg.level_begin_param

    self.num_filter_parameters = 2

  def filter_param_regressor(self, features):
    return tf.sigmoid(features)

  def process(self, img, param):
    lower = param[:, 0]
    upper = param[:, 1] + 1
    lower = lower[:, None, None, None]
    upper = upper[:, None, None, None]
    return tf.clip_by_value((img - lower) / (upper - lower + 1e-6), 0.0, 1.0)

  # def visualize_filter(self, debug_info, canvas):
  #   level = list(map(float, debug_info['filter_parameters']))
  #   level[1] += 1
  #   cv2.rectangle(canvas, (8, 40), (56, 52), (1, 1, 1), cv2.FILLED)
  #   cv2.putText(canvas, '%.2f %.2f' % tuple(level), (8, 48),
  #               cv2.FONT_HERSHEY_SIMPLEX, 0.25, (0, 0, 0))


class SaturationPlusFilter(Filter):

  def __init__(self, net, cfg):
    Filter.__init__(self, net, cfg)
    self.short_name = 'S+'
    self.begin_filter_parameter = cfg.saturation_begin_param

    self.num_filter_parameters = 1

  def filter_param_regressor(self, features):
    return tf.sigmoid(features)

  def process(self, img, param, defog, IcA):
    img = tf.minimum(img, 1.0)
    hsv = tf.image.rgb_to_hsv(img)
    s = hsv[:, :, :, 1:2]
    v = hsv[:, :, :, 2:3]
    # enhanced_s = s + (1 - s) * 0.7 * (0.5 - tf.abs(0.5 - v)) ** 2
    enhanced_s = s + (1 - s) * (0.5 - tf.abs(0.5 - v)) * 0.8
    hsv1 = tf.concat([hsv[:, :, :, 0:1], enhanced_s, hsv[:, :, :, 2:]], axis=3)
    full_color = tf.image.hsv_to_rgb(hsv1)

    param = param[:, :, None, None]
    color_param = param
    img_param = 1.0 - param

    return img * img_param + full_color * color_param

  # def visualize_filter(self, debug_info, canvas):
  #   exposure = debug_info['filter_parameters'][0]
  #   if canvas.shape[0] == 64:
  #     cv2.rectangle(canvas, (8, 40), (56, 52), (1, 1, 1), cv2.FILLED)
  #     cv2.putText(canvas, 'S %+.2f' % exposure, (8, 48),
  #                 cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0))
  #   else:
  #     self.draw_high_res_text('Saturation %+.2f' % exposure, canvas)

# ----------Filter模块的参数------------
from easydict import EasyDict as edict

cfg = edict()

# Gamma = 1/x ~ x
# cfg.curve_steps = 8
cfg.curve_steps = 1

cfg.gamma_range = 3
cfg.exposure_range = 3.5
cfg.wb_range = 1.1
cfg.color_curve_range = (0.90, 1.10)
cfg.lab_curve_range = (0.90, 1.10)
cfg.tone_curve_range = (0.5, 2)
cfg.defog_range = (0.1, 1.0)
cfg.usm_range = (0.0, 5)
cfg.cont_range = (0.0, 1.0)
#————————————————————————————————————————————————————————————————
# cfg.filters = [
#     ExposureFilter, GammaFilter, ImprovedWhiteBalanceFilter,
#     SaturationPlusFilter, ToneFilter, ContrastFilter, WNBFilter, ColorFilter
# ]
#——————————————————————————————————————————————————————————————


# cfg.filters = [ExposureFilter, GammaFilter, ContrastFilter, UsmFilter]
# cfg.num_filter_parameters = 4
# # 这里的配置均被用于DIF模块的滤波操作
# cfg.exposure_begin_param = 0
# cfg.gamma_begin_param = 1
# cfg.contrast_begin_param = 2
# cfg.usm_begin_param = 3

# cfg.filters = [ExposureFilter, GammaFilter, ToneFilter, ContrastFilter, UsmFilter]
# cfg.num_filter_parameters = 12
# # 这里的配置均被用于DIF模块的滤波操作
# cfg.exposure_begin_param = 0
# cfg.gamma_begin_param = 1
# cfg.tone_begin_param = 2
# cfg.contrast_begin_param = 10
# cfg.usm_begin_param = 11

# cfg.filters = [ExposureFilter, GammaFilter, ToneFilter, ContrastFilter, UsmFilter]
# cfg.num_filter_parameters = 5
# # 这里的配置均被用于DIF模块的滤波操作
# cfg.exposure_begin_param = 0
# cfg.gamma_begin_param = 1
# cfg.tone_begin_param = 2
# cfg.contrast_begin_param = 3
# cfg.usm_begin_param = 4

cfg.filters = [ImprovedWhiteBalanceFilter, GammaFilter, UsmFilter]
cfg.num_filter_parameters = 5
# 这里的配置均被用于DIF模块的滤波操作
cfg.wb_begin_param = 0
cfg.gamma_begin_param = 3
cfg.usm_begin_param = 4

# # cfg.filters = [GammaFilter, DefogFilter]
# cfg.num_filter_parameters = 2
# # 这里的配置均被用于DIF模块的滤波操作
# cfg.gamma_begin_param = 0
# cfg.defog_begin_param = 1

# # cfg.filters = [DefogFilter]
# cfg.num_filter_parameters = 1
# # 这里的配置均被用于DIF模块的滤波操作
# cfg.defog_begin_param = 0

# # cfg.filters = [UsmFilter]
# cfg.num_filter_parameters = 1
# # 这里的配置均被用于DIF模块的滤波操作
# cfg.usm_begin_param = 0

# cfg.filters = [DefogFilter, UsmFilter]
# cfg.num_filter_parameters = 2
# # 这里的配置均被用于DIF模块的滤波操作
# cfg.defog_begin_param = 0
# cfg.usm_begin_param = 1

# cfg.filters = [ExposureFilter, GammaFilter, ToneFilter, ContrastFilter, UsmFilter]
# cfg.num_filter_parameters = 5
# # 这里的配置均被用于DIF模块的滤波操作
# cfg.exposure_begin_param = 0
# cfg.gamma_begin_param = 1
# cfg.tone_begin_param = 2
# cfg.contrast_begin_param = 10
# cfg.usm_begin_param = 11


# # cfg.filters = [
# #     DefogFilter, ImprovedWhiteBalanceFilter,  GammaFilter, ToneFilter, ContrastFilter
# # ]
# cfg.num_filter_parameters = 14
# # 这里的配置均被用于DIF模块的滤波操作
# cfg.defog_begin_param = 0
# cfg.wb_begin_param = 1
# cfg.gamma_begin_param = 4
# cfg.tone_begin_param = 5
# cfg.contrast_begin_param = 13

# cfg.filters = [
#     ImprovedWhiteBalanceFilter,  GammaFilter, ToneFilter, ContrastFilter, UsmFilter
# ]
# cfg.num_filter_parameters = 5
# # 这里的配置均被用于DIF模块的滤波操作
# cfg.wb_begin_param = 0
# cfg.gamma_begin_param = 3
# cfg.tone_begin_param = 4
# cfg.contrast_begin_param = 12
# cfg.usm_begin_param = 13

# # cfg.filters = [
# #     ImprovedWhiteBalanceFilter,  GammaFilter, ToneFilter, ContrastFilter
# # ]
# cfg.num_filter_parameters = 13
# # 这里的配置均被用于DIF模块的滤波操作
# cfg.wb_begin_param = 0
# cfg.gamma_begin_param = 3
# cfg.tone_begin_param = 4
# cfg.contrast_begin_param = 12

# # cfg.filters = [
# #     DefogFilter, ExposureFilter, ImprovedWhiteBalanceFilter, SaturationPlusFilter,
# #     GammaFilter, ToneFilter, ContrastFilter, UsmFilter
# # ]
# cfg.num_filter_parameters = 17
# # 这里的配置均被用于DIF模块的滤波操作
# cfg.defog_begin_param = 0
# cfg.exposure_begin_param = 1
# cfg.wb_begin_param = 2
# cfg.saturation_begin_param = 5
# cfg.gamma_begin_param = 6
# cfg.tone_begin_param = 7
# cfg.contrast_begin_param = 15
# cfg.usm_begin_param = 16

# # cfg.filters = [
# #     ImprovedWhiteBalanceFilter,  GammaFilter, ExposureFilter,
# #     ToneFilter, ContrastFilter, DefogFilter
# # ]
# cfg.num_filter_parameters = 15
# # 这里的配置均被用于DIF模块的滤波操作
# cfg.wb_begin_param = 0
# cfg.gamma_begin_param = 3
# cfg.exposure_begin_param = 4
# cfg.tone_begin_param = 5
# cfg.contrast_begin_param = 13
# cfg.defog_begin_param = 14
# cfg.color_begin_param = 5



# ----------DIF模块------------
class DIF(nn.Module):
    def __init__(self, Filters):
        super(DIF, self).__init__()
        self.Filters = Filters

    def forward(self, img_input, Pr):
        filtered_image_batch = img_input
        filters = [x(img_input, cfg) for x in self.Filters]
        filter_parameters = []
        filtered_images = []
        for j, filter in enumerate(filters):
            filtered_image_batch, filter_parameter = filter.apply(
                filtered_image_batch, Pr)
            filter_parameters.append(filter_parameter)
            filtered_images.append(filtered_image_batch)
        return filtered_image_batch, filtered_images, Pr, filter_parameters
    # ----------IPAM模块------------


def conv_downsample(in_filters, out_filters, normalization=False):
    layers = [nn.Conv2d(in_filters, out_filters, 3, stride=2, padding=1)]
    layers.append(nn.LeakyReLU(0.2))
    if normalization:
        layers.append(nn.InstanceNorm2d(out_filters, affine=True))
    return layers


class IPAM(nn.Module):
    def __init__(self, c1, c2):
        super(IPAM, self).__init__()

        self.CNN_PP = nn.Sequential(
            # nn.Upsample(size=(256, 256), mode='bilinear'),
            nn.Upsample(size=(256, 256), mode='bilinear', align_corners=False),
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.InstanceNorm2d(16, affine=True),
            *conv_downsample(16, 32, normalization=True),
            *conv_downsample(32, 64, normalization=True),
            *conv_downsample(64, 128, normalization=True),
            *conv_downsample(128, 128),
            # *discriminator_block(128, 128, normalization=True),
            nn.Dropout(p=0.5),
            nn.Conv2d(128, cfg.num_filter_parameters, 8, padding=0),
        )

        # Filters = [ExposureFilter, GammaFilter, ContrastFilter, UsmFilter]
        Filters = cfg.filters

        self.dif = DIF(Filters)

    def forward(self, img_input):
        Pr = self.CNN_PP(img_input)
        out = self.dif(img_input, Pr)
        return out[0]

class IPAM_CatOrigin(nn.Module):
    def __init__(self, c1, c2):
        super(IPAM, self).__init__()

        self.CNN_PP = nn.Sequential(
            # nn.Upsample(size=(256, 256), mode='bilinear'),
            nn.Upsample(size=(256, 256), mode='bilinear', align_corners=False),
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.InstanceNorm2d(16, affine=True),
            *conv_downsample(16, 32, normalization=True),
            *conv_downsample(32, 64, normalization=True),
            *conv_downsample(64, 128, normalization=True),
            *conv_downsample(128, 128),
            # *discriminator_block(128, 128, normalization=True),
            nn.Dropout(p=0.5),
            nn.Conv2d(128, cfg.num_filter_parameters, 8, padding=0),
        )

        # Filters = [ExposureFilter, GammaFilter, ContrastFilter, UsmFilter]
        Filters = cfg.filters

        self.dif = DIF(Filters)

    def forward(self, img_input):
        Pr = self.CNN_PP(img_input)
        out = self.dif(img_input, Pr)
        feature_cat = torch.cat([img_input, out[0]], dim=1)
        return feature_cat