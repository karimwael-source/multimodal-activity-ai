import unittest
import numpy as np
import torch
from activity.features import flow_descriptor, audio_descriptor
from activity.learning import fit_preprocessing, transform_preprocessing, FusionNet

class LearningContracts(unittest.TestCase):
    def test_motion_responds_to_translation(self):
        a=np.zeros((112,112),np.uint8);a[30:75,25:70]=200
        b=np.roll(a,3,axis=1)
        still=flow_descriptor(a,a);moving=flow_descriptor(a,b)
        self.assertGreater(moving[0],still[0]+.05)
        self.assertTrue(np.isfinite(moving).all())

    def test_audio_rejects_silence_and_extracts_real_signal(self):
        with self.assertRaises(ValueError):audio_descriptor(np.zeros(32000,np.float32),16000)
        y=np.sin(2*np.pi*440*np.arange(32000)/16000).astype(np.float32)*.2
        f=audio_descriptor(y,16000)
        self.assertEqual(f.shape,(174,));self.assertTrue(np.isfinite(f).all())

    def test_test_words_do_not_enter_training_vocabulary(self):
        video=np.arange(24,dtype=np.float32).reshape(4,6)
        audio=np.arange(16,dtype=np.float32).reshape(4,4)
        text=['turn the wrench','press the handle','secretunseenword handle','secretunseenword']
        prep=fit_preprocessing(video,audio,text,np.array([0,1]))
        self.assertNotIn('secretunseenword',prep['tfidf'].vocabulary_)
        self.assertTrue(np.allclose(prep['video_scaler'].mean_,video[:2].mean(0)))
        arrays=transform_preprocessing(prep,video,audio,text)
        self.assertEqual(len(arrays),3)
        self.assertTrue(all(len(a)==4 for a in arrays))

    def test_model_checkpoint_roundtrip(self):
        model=FusionNet([7,5,9],(0,1,2),5).eval()
        x=[torch.randn(3,k) for k in [7,5,9]]
        restored=FusionNet([7,5,9],(0,1,2),5).eval();restored.load_state_dict(model.state_dict())
        torch.testing.assert_close(model(x),restored(x))

if __name__=='__main__':unittest.main()
