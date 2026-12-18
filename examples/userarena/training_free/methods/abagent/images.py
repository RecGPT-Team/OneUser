"""Native ABAgent screenshot formatting, backed by the public renderer."""
import base64
from io import BytesIO
from recagent import ipv_snapshot


class PublicRenderer:
    def __init__(self, session):
        self.renderer = session.renderer

    def render(self, observation):
        return self.renderer.render(observation.public_observation)

    def _get(self, url):
        return self.renderer.store.load(url) if url else None

    @staticmethod
    def observation_note(observation):
        snapshot = getattr(observation, "snapshot", None)
        if observation.screen_type != "ipv" or snapshot is None:
            return ""
        if snapshot.params_open:
            return ""
        if snapshot.subpage == ipv_snapshot.SUBPAGE_COMMENT_DETAIL:
            return "图片说明：使用评论列表截图作为参考；选中的评论详情以本轮文字观测为准，图片不表示已展开该评论。"
        if snapshot.subpage != ipv_snapshot.SUBPAGE_MAIN or snapshot.sku_open:
            return ""
        if snapshot.hero_zoomed or int(snapshot.hero_index or 0) != 0:
            return "图片说明：主图滑动或放大后使用商品详情首图作为参考；图片不表示实际轮播序号或放大效果。"
        return ""

class Screenshots:
    def bind(self, session):
        self.renderer = PublicRenderer(session)
        self.feed_frames = {i: s.gui_image for i, s in enumerate(session.public.gt_trajectory)
                            if s.screen_type == "feed"}

    def content(self, observation, replay_index=None):
        if replay_index is None:
            image = self.renderer.render(observation)
            note = self.renderer.observation_note(observation)
        else:
            url = (self.feed_frames.get(replay_index, '') if observation.screen_type == 'feed'
                   else getattr(observation.snapshot, 'screenshot_url', ''))
            image = self.renderer._get(url)
            note = ''
        if image is None:
            return [], 'No screenshot is available for this observation; use the page text.'
        buffer = BytesIO()
        image.save(buffer, format='JPEG')
        url = 'data:image/jpeg;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')
        return [{'type': 'image_url', 'image_url': {'url': url, 'detail': 'low'}}], note
