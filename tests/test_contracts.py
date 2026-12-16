import unittest
import numpy as np
import pandas as pd
from activity.data import parse_srt, grouped_split, assert_groups, safe_member, canonical_groups, shift_srt


class DataContracts(unittest.TestCase):
    def test_srt_is_speech_without_indices_timestamps_or_tags(self):
        cues = parse_srt('1\n00:00:01,500 --> 00:00:04,000\n<i>Lift the jack.</i>\n\n2\n00:00:04,100 --> 00:00:06,000\nTurn the handle.\n')
        self.assertEqual(cues[0], (1.5, 4., 'Lift the jack.'))
        self.assertEqual(cues[1][2], 'Turn the handle.')

    def test_groups_cannot_leak_even_when_video_has_multiple_rows(self):
        df=pd.DataFrame([{'id':f'{c}_{g}_{i}','label':c,'source_group':f'{c}_{g}'} for c in range(3) for g in range(20) for i in range(2)])
        df['split']=grouped_split(df,42)
        assert_groups(df)
        for c in range(3):self.assertEqual(set(df[df.label==c].split),{'train','validation','test'})
        self.assertTrue(np.array_equal(df.split,grouped_split(df,42)))

    def test_rejects_tar_traversal_and_links(self):
        self.assertTrue(safe_member('data_release/coffee/videos/coffee_0001.mpg'))
        for name in ['../outside','/absolute','data_release/../../outside','C:/outside']:
            self.assertFalse(safe_member(name))

    def test_duplicate_video_hashes_share_a_group(self):
        d=pd.DataFrame({'source_group':['a','b','b','c'],'video_sha256':['same','same','other','different'],'label':[0,0,0,1]})
        g=canonical_groups(d)
        self.assertEqual(g[0],g[1]);self.assertEqual(g[1],g[2]);self.assertNotEqual(g[0],g[3])

    def test_original_clock_subtitles_shift_to_clip_clock(self):
        source='1\n00:01:22,090 --> 00:01:24,190\nSet the parking brake.\n'
        self.assertEqual(parse_srt(shift_srt(source,80)),[(2.09,4.19,'Set the parking brake.')])


if __name__=='__main__':unittest.main()
