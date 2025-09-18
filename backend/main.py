from typing import List
import modal
import os
import uuid
import base64
import requests
import boto3

from pydantic import BaseModel



from prompts import LYRICS_GENERATOR_PROMPT, PROMPT_GENERATOR_PROMPT


app = modal.App("music-generator")

image = (
    modal.Image.debian_slim()
    .apt_install("git")
    .pip_install_from_requirements("requirements.txt")
    .run_commands(["git clone https://github.com/ace-step/ACE-Step.git /tmp/ACE-Step","cd /tmp/ACE-Step && pip install ."])
    .env({"HF_HOME":"/.cache/huggingface"})
    .add_local_python_source("prompts")
)
model_volume = modal.Volume.from_name("ace-step-models", create_if_missing=True)
hf_volume = modal.Volume.from_name("qwen-hf-cache", create_if_missing=True)

music_gen_secrets = modal.Secret.from_name("music-gen-secret")

class AudioGenerationBase(BaseModel):
    audio_duration: float = 180.0
    seed: int = -1
    guidance_scale: float = 15.0
    infer_step: int = 60
    instrumental: bool = False

class GenerateFromDescriptionResquest(AudioGenerationBase):
    full_described_song: str

class GenerateWithCustomLyricsRequest(AudioGenerationBase):
    prompt: str
    lyrics: str

class GenerateWithDescribedLyricsRequest(AudioGenerationBase):
    prompt: str
    described_lyrics: str

class GenerateMusicResponseS3(BaseModel):
    s3_key: str
    cover_image_s3_key: str
    categories: List[str]

class GenerateMusicResponse(BaseModel):
    audio_data: str


# @app.function(image=image,gpu="H100",secrets=[modal.Secret.from_name("music-gen-secret")])
# def function_test():
#     print("Hello")
#     print(os.environ["test"])

@app.cls(
    image=image,
    gpu="L40S",
    volumes={"/models": model_volume, "/.cache/huggingface":hf_volume},
    secrets=[music_gen_secrets],
    scaledown_window=15
)
class MusicGenServer:
    @modal.enter()
    def load_model(self):
        from acestep.pipeline_ace_step import ACEStepPipeline 
        from transformers import AutoModelForCausalLM, AutoTokenizer  
        from diffusers import AutoPipelineForText2Image  
        import torch          

        # Music Generation Model
        self.music_model = ACEStepPipeline(
            checkpoint_dir="/models",
            dtype="bfloat16",
            torch_compile=False,
            cpu_offload=False,
            overlapped_decode=False
        )

        # Large Language Model
        model_id = "Qwen/Qwen2-7B-Instruct"
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        self.llm_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype="auto",
            device_map="auto",
            cache_dir="/.cache/huggingface"
        )

        # Stable diffusion model (thumbnails)
        self.image_pipe = AutoPipelineForText2Image.from_pretrained(
            "stabilityai/sdxl-turbo", torch_dtype=torch.float16, variant="fp16", cache_dir="/.cache/huggingface"
        )
        self.image_pipe.to("cuda")

    def prompt_qwen(self, question: str):
        # prompt = "Give me a short introduction to large language model."
        messages = [
            
            {"role": "user", "content": question}
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.llm_model.device)

        generated_ids = self.llm_model.generate(
            model_inputs.input_ids,
            max_new_tokens=512
        )
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response

    def generate_prompt(self, description: str):
        # Insert description into a template
        full_prompt = PROMPT_GENERATOR_PROMPT.format(user_prompt=description)
        
        # Run LLM inferene and return that
        return self.prompt_qwen(full_prompt)
    
    def generate_lyrics(self, description: str):
        # Insert description into a template
        full_prompt = LYRICS_GENERATOR_PROMPT.format(description=description)
        
        # Run LLM inferene and return that
        return self.prompt_qwen(full_prompt)
    
    def generate_categories(self, description: str) -> List[str]:
        prompt = f"Based on the following music description, list 3-5 relevant genres or categories as a comma-seperated list. For example: Pop, Electronic, Sad, 80s. Description: `{description}`"

        response_text = self.prompt_qwen(prompt)
        categories = [cat.strip() for cat in response_text.split(",") if cat.strip()]
        return categories

    def generate_and_upload_to_s3(
            self,
            prompt: str,
            lyrics: str,
            instrumental: bool,
            audio_duration: float,
            infer_step: int,
            guidance_scale: float,
            seed: int,
            description_for_categorization: str
    ) -> GenerateMusicResponseS3:
        final_lyrics = "[instrumental]" if instrumental else lyrics
        print(f"Generate lyrics: \n{final_lyrics}")
        print(f"Prompt: \n{prompt}")

        s3_client = boto3.client("s3")
        bucket_name = os.environ["S3_BUCKET_NAME"]

        output_dir="/tmp/outputs"
        os.makedirs(output_dir)
        output_path= os.path.join(output_dir, f"{uuid.uuid4()}.wav")

        self.music_model(
            prompt=prompt,
            lyrics=final_lyrics,
            audio_duration=audio_duration,
            infer_step=infer_step,
            guidance_scale=guidance_scale,
            save_path=output_path,
            manual_seeds=str(seed)
        )

        audio_s3_key = f"{uuid.uuid4()}.wav"
        s3_client.upload_file(output_path, bucket_name, audio_s3_key)
        os.remove(output_path)

        #Thumbnail generation
        thumbnail_prompt = f"{prompt},album cover art"
        image = self.image_pipe(prompt=thumbnail_prompt, num_inference_steps=2, guidance_scale=0.0).images[0]
        
        image_output_path= os.path.join(output_dir, f"{uuid.uuid4()}.png")
        image.save(image_output_path)

        image_s3_key = f"{uuid.uuid4()}.png"
        s3_client.upload_file(image_output_path, bucket_name, image_s3_key)
        os.remove(image_output_path)



        # Category generation
        categories = self.generate_categories(description_for_categorization)

        return GenerateMusicResponseS3(
            s3_key=audio_s3_key,
            cover_image_s3_key=image_s3_key,
            categories=categories
        )


    @modal.fastapi_endpoint(method="POST",requires_proxy_auth=True)
    def generate(self) -> GenerateMusicResponse:
        output_dir="/tmp/outputs"
        os.makedirs(output_dir)
        output_path= os.path.join(output_dir, f"{uuid.uuid4()}.wav")

        self.music_model(
            prompt="electronic rap",
            lyrics="[verse]\nWaves on the bass, pulsing in the speakers,\nTurn the dial up, we chasing six-figure features,\nGrinding on the beats, codes in the creases,\nDigital hustler, midnight in sneakers.\n\n[chorus]\nElectro vibes, hearts beat with the hum,\nUrban legends ride, we ain't ever numb,\nCircuits sparking live, tapping on the drum,\nLiving on the edge, never succumb.\n\n[verse]\nSynthesizers blaze, city lights a glow,\nRhythm in the haze, moving with the flow,\nSwagger on stage, energy to blow,\nFrom the blocks to the booth, you already know.\n\n[bridge]\nNight's electric, streets full of dreams,\nBass hits collective, bursting at seams,\nHustle perspective, all in the schemes,\nRise and reflective, ain't no in-betweens.\n\n[verse]\nVibin' with the crew, sync in the wire,\nGot the dance moves, fire in the attire,\nRhythm and blues, soul's our supplier,\nRun the digital zoo, higher and higher.\n\n[chorus]\nElectro vibes, hearts beat with the hum,\nUrban legends ride, we ain't ever numb,\nCircuits sparking live, tapping on the drum,\nLiving on the edge, never succumb.",
            audio_duration=180,
            infer_step=60,
            guidance_scale=15,
            save_path=output_path
        )

        with open(output_path, "rb") as f:
            audio_bytes = f.read()

        audio_b64 = base64.b64encode(audio_bytes).decode("utf-8")

        os.remove(output_path)

        return GenerateMusicResponse(audio_data=audio_b64)

    @modal.fastapi_endpoint(method="POST",requires_proxy_auth=True)
    def generate_from_description(self, request: GenerateFromDescriptionResquest) -> GenerateMusicResponseS3:
        # Generate a prompt
        prompt = self.generate_prompt(request.full_described_song)

        # Generating lyrics
        lyrics = ""
        if not request.instrumental:
            lyrics = self.generate_lyrics(request.full_described_song)
        return self.generate_and_upload_to_s3(prompt=prompt, lyrics=lyrics, description_for_categorization=request.full_described_song, **request.model_dump(exclude=("full_described_song")))
        


    @modal.fastapi_endpoint(method="POST",requires_proxy_auth=True)
    def generate_with_lyrics(self, request: GenerateWithCustomLyricsRequest) -> GenerateMusicResponseS3:
        return self.generate_and_upload_to_s3(prompt=request.prompt, lyrics=request.lyrics, description_for_categorization=request.prompt, **request.model_dump(exclude=("prompt", "lyrics")))

    @modal.fastapi_endpoint(method="POST",requires_proxy_auth=True)
    def generate_with_described_lyrics(self, request: GenerateWithDescribedLyricsRequest) -> GenerateMusicResponseS3:
        # Generating lyrics
        lyrics = ""
        if not request.instrumental:
            lyrics = self.generate_lyrics(request.described_lyrics)
        return self.generate_and_upload_to_s3(prompt=request.prompt, lyrics=lyrics, description_for_categorization=request.prompt, **request.model_dump(exclude=("described_lyrics","prompt")))


@app.local_entrypoint()
def main():
    print("Starting music generation process...")
    
    # function_test.remote()
    server = MusicGenServer()
    endpoint_url = server.generate_with_lyrics.get_web_url()
    
    print(f"Making request to: {endpoint_url}")
    print("This may take several minutes for music generation...")

    # request_data = GenerateFromDescriptionResquest(
    #     full_described_song="A heartfelt song that blends emotional lyrics with a soothing melody, capturing feelings of longing and hope for a brighter tomorrow.",
    #     guidance_scale=15
    # )

    request_data = GenerateWithCustomLyricsRequest(
        prompt="Trap, hip-hop ",
        lyrics="""[Intro]
        Softly rising sun, paints the sky anew,
        Hopeful whispers fill the morning dew.
        Dreams of a brighter day, they gently call,
        In this moment, all feels well, it all feels real.

        [Verse 1]
        Stars fade into memory, as dawn breaks the night,
        Memories of yesterday, they're now a distant light.
        Longing for a future where shadows take flight,
        Heart yearns for a new day, a brand new sight.

        [Chorus]
        In the warmth of hope, our hearts begin to sing,
        Melodies of tomorrow, echoing through the spring.
        Let love's sweet harmony, guide us to the light,
        In the symphony of dreams, we'll find our guiding light.

        [Verse 2]
        Echoes of laughter mix with morning's gentle breeze,
        Childlike wonder in every breath we seize.
        As dawn unveils its beauty, fears slowly ease,
        In this peaceful awakening, hope is what we seize.

        [Chorus]
        In the warmth of hope, our hearts begin to sing,
        Melodies of tomorrow, echoing through the spring.
        Let love's sweet harmony, guide us to the light,
        In the symphony of dreams, we'll find our guiding light.

        [Bridge]
        Sunlight dances on the horizon, painting the sky,
        In this moment, all seems right, in this new beginning.
        With each step forward, fears start to subside,
        In this hopeful journey, we'll find our way.

        [Verse 3]
        As the world awakens, we carry the dawn,
        With each breath, we breathe life, and let it resound.
        Together, we build a future, where love and kindness reign,
        In this symphony of hope, we'll find our shared refrain.

        [Chorus]
        In the warmth of hope, our hearts begin to sing,
        Melodies of tomorrow, echoing through the spring.
        Let love's sweet harmony, guide us to the light,
        In the symphony of dreams, we'll find our guiding light.

        [Outro]
        As the sun sets, painting the sky with hues of gold,
        We hold onto hope, for brighter days unfold.
        In this song of tomorrow, let our hearts unfold,
        For in the symphony of dreams, we'll find our guiding light.""",
        guidance_scale=15
    )

    # Modal-Key: wk-zzMieXdof2vthfwCqt4WOc
    # Modal-Secret: ws-EsjJqktsUCZiabfR6yulD2
    header = {
        "Modal-Key": "wk-zzMieXdof2vthfwCqt4WOc",
        "Modal-Secret": "ws-EsjJqktsUCZiabfR6yulD2",
    }

    try:
        payload = request_data.model_dump()
        # Add timeout to prevent hanging
        response = requests.post(endpoint_url, timeout=300, json=payload, headers=header)  # 5 minute timeout
        print(f"Response status: {response.status_code}")
        
        if response.status_code == 200:
            print("Music generation completed successfully!")
            print("Processing response...")
            
            result = GenerateMusicResponseS3(**response.json())
            print("Response parsed successfully")
            
            print("Decoding audio data...")
            # audio_bytes = base64.b64decode(result.audio_data)
            
            # output_filename = "generated.wav"
            # print(f"Saving audio to: {output_filename}")
            # with open(output_filename, "wb") as f:
            #     f.write(audio_bytes)
            
            # print(f"✅ Audio saved successfully to: {output_filename}")
            # print(f"📁 File size: {len(audio_bytes)} bytes")
            print("🎵 Music generation process completed!")
            print(f"Success: {result.s3_key}, {result.cover_image_s3_key}, {result.categories}")
        else:
            print(f"❌ Error: HTTP {response.status_code}")
            print(f"Response: {response.text}")
            
    except requests.exceptions.Timeout:
        print("❌ Error: Request timed out after 5 minutes")
        print("The music generation may still be running on Modal. Check the Modal dashboard.")
    except requests.exceptions.RequestException as e:
        print(f"❌ Error making request: {e}")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
    