import torch
from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import StableDiffusionPipeline
from flask import Flask, request, jsonify, send_file
import io
import sys
import argparse
from pyngrok import ngrok
import threading
import time
import os
from PIL import Image
import numpy as np
import traceback
import logging
import datetime
import base64
from typing import Any, Union, List, Tuple
import gc
import re

# Add transformers for text generation
from transformers import pipeline

app = Flask(__name__)

# Global variable for the pipeline
pipe = None
model_loading = True
model_load_error = None

# Global variable for text generation pipeline
text_generator = None
text_model_loading = True
text_model_load_error = None

def cleanup_memory():
    """Force garbage collection and clear CUDA cache"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

def load_model():
    """Load Stable Diffusion model with memory optimizations for Railway"""
    global pipe, model_loading, model_load_error
    print("\n" + "="*80)
    print("LOADING STABLE DIFFUSION MODEL (RAILWAY OPTIMIZED)")
    print("="*80)
    
    # Get Hugging Face token from environment variable or None
    hf_token = os.getenv("HF_TOKEN")
    
    print(f"HF_TOKEN set: {hf_token is not None}")
    if hf_token:
        print(f"HF_TOKEN (first 5 chars): {hf_token[:5] if len(hf_token) > 5 else 'too short'}")
    
    try:
        print("Starting model download (this may take several minutes on first run)...")
        print("Model files will be downloaded to:", os.getenv("HF_HOME", "default cache directory"))
        
        # Determine device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")
        
        if device == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        
        # Clean memory before loading
        cleanup_memory()
        
        print("\n[1/3] Downloading Stable Diffusion model...")
        # Use Stable Diffusion v1.5 - lighter than FLUX, perfect for Railway
        pipe = StableDiffusionPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            use_safetensors=True,
            token=hf_token,
            low_cpu_mem_usage=True,  # Important for Railway
            variant="fp16" if device == "cuda" else None
        )
        
        print("\n[2/3] Moving model to device with memory optimizations...")
        
        if device == "cuda":
            pipe = pipe.to("cuda")
            print("✓ Model moved to GPU")
            
            # Enable all memory optimizations for Railway
            try:
                pipe.enable_attention_slicing(1)  # Maximum slicing
                print("✓ Attention slicing enabled (max)")
            except Exception as e:
                print(f"⚠ Could not enable attention slicing: {e}")
            
            try:
                pipe.enable_vae_slicing()
                print("✓ VAE slicing enabled")
            except Exception as e:
                print(f"⚠ Could not enable VAE slicing: {e}")
            
            try:
                # Enable model CPU offload for lower memory
                pipe.enable_model_cpu_offload()
                print("✓ Model CPU offload enabled (lowest memory mode)")
            except Exception as e:
                print(f"⚠ Could not enable CPU offload: {e}")
        else:
            print("✓ Running on CPU")
        
        # Clean memory after loading
        cleanup_memory()
        
        print("\n[3/3] Finalizing model setup...")
        model_loading = False
        print("\n" + "="*80)
        print("✓ STABLE DIFFUSION MODEL LOADED SUCCESSFULLY!")
        print("="*80 + "\n")
        
    except Exception as e:
        error_msg = f"Error loading model: {e}"
        print("\n" + "="*80)
        print("✗ MODEL LOADING FAILED!")
        print("="*80)
        print(error_msg)
        print("\nFull traceback:")
        traceback.print_exc()
        print("="*80 + "\n")
        model_loading = False
        model_load_error = error_msg
        pipe = None
        cleanup_memory()

def load_text_model():
    """Load lightweight text generation model AFTER image model is loaded"""
    global text_generator, text_model_loading, text_model_load_error
    
    # Wait for image model to finish loading first
    print("\n⏳ Waiting for Stable Diffusion model to finish loading...")
    while model_loading:
        time.sleep(1)
    
    if pipe is None:
        print("⚠ Skipping text model - image model failed to load")
        text_model_loading = False
        text_model_load_error = "Image model failed, text model skipped"
        return
    
    print("\n" + "="*80)
    print("LOADING TEXT GENERATION MODEL (SEQUENTIAL LOADING)")
    print("="*80)
    
    try:
        # Clean memory before loading second model
        cleanup_memory()
        time.sleep(2)  # Give system time to free memory
        
        print("[1/2] Downloading GPT-2 model...")
        # Use a more capable model for better story generation
        text_generator = pipeline(
            "text-generation",
            model="gpt2-medium",  # Better model for story generation
            device=0 if torch.cuda.is_available() else -1,
            model_kwargs={"low_cpu_mem_usage": True}
        )
        
        print("[2/2] Finalizing text model setup...")
        cleanup_memory()
        
        text_model_loading = False
        print("\n" + "="*80)
        print("✓ TEXT GENERATION MODEL LOADED SUCCESSFULLY!")
        print("="*80 + "\n")
        
    except Exception as e:
        error_msg = f"Error loading text model: {e}"
        print("\n" + "="*80)
        print("✗ TEXT MODEL LOADING FAILED!")
        print("="*80)
        print(error_msg)
        print("\nFull traceback:")
        traceback.print_exc()
        print("="*80 + "\n")
        text_model_loading = False
        text_model_load_error = error_msg
        text_generator = None
        cleanup_memory()

@app.route('/generate', methods=['POST'])
def generate_image():
    global pipe, model_loading, model_load_error
    
    if model_loading:
        return jsonify({'error': 'Model is still loading, please wait...', 'loading': True}), 503
    
    if pipe is None:
        error = model_load_error if model_load_error else 'Model failed to load. Check logs.'
        return jsonify({'error': error, 'loading': False}), 500
    
    try:
        data = request.json
        if data is None:
            return jsonify({'error': 'Invalid JSON data'}), 400
            
        prompt = data.get('prompt', '') if data else ''
        num_inference_steps = data.get('steps', 20) if data else 20  # Railway optimized
        
        if not prompt:
            return jsonify({'error': 'Prompt is required'}), 400
            
        print(f"\n📸 Generating image for prompt: {prompt}")
        start_time = time.time()
        
        # Clean memory before generation
        cleanup_memory()
        
        # Generate image with Railway-optimized settings
        result = pipe(
            prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=7.5,
            height=512,  # Fixed size for consistency
            width=512
        )
        
        elapsed = time.time() - start_time
        print(f"✓ Image generated in {elapsed:.2f} seconds")
        
        # Clean memory after generation
        cleanup_memory()
        
        # Handle different return types
        image = None
        try:
            images_attr = getattr(result, 'images', None)
            if images_attr is not None and isinstance(images_attr, (list, tuple)) and len(images_attr) > 0:
                image = images_attr[0]
        except:
            pass
            
        if image is None:
            try:
                if isinstance(result, (list, tuple)) and len(result) > 0:
                    image = result[0]
            except:
                pass
        
        if image is None:
            return jsonify({'error': 'Failed to generate image - unknown return format'}), 500
        
        # Convert to PIL Image if needed
        if isinstance(image, np.ndarray):
            if image.ndim == 3 and image.shape[2] == 3:
                if image.max() <= 1.0:
                    image = (image * 255).astype(np.uint8)
                image = Image.fromarray(image)
            else:
                image = Image.fromarray(image)
        elif hasattr(image, '__class__') and 'Tensor' in str(type(image)):
            try:
                # Check if it's actually a PyTorch tensor before calling cpu()
                import torch
                if isinstance(image, torch.Tensor):
                    image_np = image.cpu().numpy()
                    if image_np.ndim == 3 and image_np.shape[0] in [1, 3, 4]:
                        if image_np.shape[0] == 1:
                            image_np = image_np[0]
                        if image_np.max() <= 1.0:
                            image_np = (image_np * 255).astype(np.uint8)
                        image = Image.fromarray(image_np)
                    else:
                        if image_np.max() <= 1.0:
                            image_np = (image_np * 255).astype(np.uint8)
                        image = Image.fromarray(image_np)
                else:
                    # If it's not a tensor, create a fallback image
                    image = Image.new('RGB', (512, 512), color='blue')
            except Exception as convert_error:
                print(f"⚠ Error converting tensor to image: {convert_error}")
                image = Image.new('RGB', (512, 512), color='blue')
        elif not isinstance(image, Image.Image):
            print("⚠ Could not convert result to PIL Image, creating fallback image")
            image = Image.new('RGB', (512, 512), color='blue')
        
        if not isinstance(image, Image.Image):
            return jsonify({'error': 'Failed to process generated image'}), 500
        
        # Convert to bytes
        img_io = io.BytesIO()
        image.save(img_io, 'PNG', optimize=True)
        img_io.seek(0)
        
        return send_file(img_io, mimetype='image/png')
        
    except Exception as e:
        print(f"✗ Error generating image: {str(e)}")
        traceback.print_exc()
        cleanup_memory()
        return jsonify({'error': str(e)}), 500

@app.route('/generate-story', methods=['POST'])
def generate_story():
    global text_generator, text_model_loading, text_model_load_error
    
    if text_model_loading:
        return jsonify({'error': 'Text model is still loading, please wait...', 'loading': True}), 503
    
    if text_generator is None:
        error = text_model_load_error if text_model_load_error else 'Text model not available.'
        return jsonify({'error': error, 'loading': False}), 500
    
    try:
        data = request.json
        if data is None:
            return jsonify({'error': 'Invalid JSON data'}), 400
            
        # Extract ALL fields with defaults - matching frontend exactly
        character_name = data.get('character_name', 'Alex')
        story_idea = data.get('story_idea', 'went on an adventure')
        story_type = data.get('story_type', 'Adventure')
        image_style = data.get('image_style', 'Colorful cartoon')
        text_style = data.get('text_style', 'Narrative')
        theme = data.get('theme', 'friendship')
        moral_lesson = data.get('moral_lesson', 'the importance of trying new things')
        max_length = data.get('max_length', 600)
        requested_pages = data.get('pages', 4)
        
        # Get story blueprint if provided
        story_blueprint = data.get('story_blueprint', {})
        
        print(f"\n📝 Received story request:")
        print(f"   Character: {character_name}")
        print(f"   Idea: {story_idea}")
        print(f"   Type: {story_type}")
        print(f"   Pages: {requested_pages}")
        print(f"   Theme: {theme}")
        
        # Create structured prompt using the new function
        story_prompt = create_structured_prompt(
            character_name=character_name,
            story_idea=story_idea,
            story_type=story_type,
            text_style=text_style,
            theme=theme,
            moral_lesson=moral_lesson,
            pages=requested_pages,
            blueprint=story_blueprint
        )
            
        print(f"📖 Generated prompt length: {len(story_prompt)}")
        start_time = time.time()
        
        cleanup_memory()
        
        # Generate the story
        result = text_generator(
            story_prompt,
            max_length=max_length,
            num_return_sequences=1,
            truncation=True,
            pad_token_id=50256,
            do_sample=True,
            temperature=0.8,
            top_p=0.9,
            repetition_penalty=1.3,
            max_new_tokens=400,
            early_stopping=True,
            length_penalty=1.1
        )
        
        elapsed = time.time() - start_time
        print(f"✓ Story generated in {elapsed:.2f} seconds")
        
        cleanup_memory()
        
        raw_story = result[0]['generated_text'] if result and len(result) > 0 else ""
        
        # Process the generated story
        processed_result = process_generated_story(
            raw_story=raw_story,
            original_prompt=story_prompt,
            character_name=character_name,
            story_idea=story_idea,
            story_type=story_type,
            theme=theme,
            requested_pages=requested_pages
        )
        
        print(f"✓ Processed into {len(processed_result['pages'])} pages")
        
        return jsonify(processed_result)
        
    except Exception as e:
        print(f"✗ Error generating story: {str(e)}")
        traceback.print_exc()
        cleanup_memory()
        return jsonify({'error': str(e)}), 500

def create_structured_prompt(character_name, story_idea, story_type, text_style, theme, moral_lesson, pages, blueprint):
    """Create a structured prompt that matches frontend expectations"""
    
    # Use blueprint if provided, otherwise create basic structure
    if blueprint and blueprint.get('structure'):
        structure_desc = "\n".join([f"Page {i+1}: {step}" for i, step in enumerate(blueprint['structure'][:pages])])
    else:
        # Default structures based on story type
        structures = {
            'ADVENTURE': [
                "Introduction of the main character and their world",
                "The adventure begins with discovering something mysterious",
                "Facing challenges and making new friends with magical creatures", 
                "Solving the main problem through teamwork and friendship",
                "Happy ending with new friendships and lessons learned"
            ],
            'EDUCATIONAL': [
                "Introducing the learning topic and curiosity",
                "Discovering new information and facts",
                "Applying the knowledge in a practical way",
                "Sharing the learning with others",
                "Reflecting on what was learned"
            ],
            'BEDTIME': [
                "Calm introduction with the main character getting ready for bed",
                "Gentle, dreamlike adventure begins with meeting new friends",
                "Learning about friendship and kindness in the dream world",
                "Peaceful resolution with feelings of safety and friendship",
                "Waking up feeling happy and comforted"
            ]
        }
        
        default_structure = structures.get(story_type.upper(), structures['ADVENTURE'])
        structure_desc = "\n".join([f"Page {i+1}: {desc}" for i, desc in enumerate(default_structure[:pages])])
    
    prompt = f"""
Write a {text_style.lower()} {story_type.lower()} children's story for ages 5-8.

STORY DETAILS:
- Main Character: {character_name}
- Story Idea: {story_idea}
- Theme: {theme}
- Moral Lesson: {moral_lesson}
- Number of Pages: {pages}

STORY STRUCTURE:
{structure_desc}

WRITING INSTRUCTIONS:
- Write exactly {pages} pages
- Each page should be 2-3 sentences
- Use simple, clear language for children
- Include descriptive details and emotions
- Make it engaging and imaginative
- Ensure positive messaging
- Create a satisfying ending

OUTPUT FORMAT:
PAGE 1: [Page Title]
[2-3 sentence content for page 1]

PAGE 2: [Page Title]
[2-3 sentence content for page 2]

... continue for all {pages} pages ...

Now write the story:
"""
    return prompt.strip()

def process_generated_story(raw_story, original_prompt, character_name, story_idea, story_type, theme, requested_pages):
    """Process the generated story into the exact format frontend expects"""
    
    # Clean the story
    story = clean_story_text(raw_story, original_prompt)
    
    # Parse pages with multiple fallback methods
    pages = parse_structured_pages(story, requested_pages)
    
    # If we don't have enough good pages, create fallback
    if len(pages) < requested_pages or not has_meaningful_content(pages):
        print("⚠️ Using fallback story generation")
        pages = create_fallback_pages(character_name, story_idea, story_type, theme, requested_pages)
        story = " ".join([page['content'] for page in pages])
    
    # Ensure exact page count
    pages = ensure_page_count(pages, requested_pages, character_name, story_type, theme)
    
    # Create response in exact format frontend expects
    return {
        'story': story,
        'pages': pages,
        'title': f"{story_type}: The Story of {character_name}",
        'metadata': {
            'character_name': character_name,
            'story_type': story_type,
            'theme': theme
        }
    }

def parse_structured_pages(story, requested_pages):
    """Parse story text into structured pages - multiple methods"""
    pages = []
    
    # Method 1: Look for PAGE X: format
    page_pattern = r'PAGE\s*(\d+):\s*(.*?)(?=(?:PAGE\s*\d+:|\Z))'
    matches = re.findall(page_pattern, story, re.IGNORECASE | re.DOTALL)
    
    for page_num, content in matches:
        try:
            page_num = int(page_num)
            if 1 <= page_num <= requested_pages:
                # Extract title and content
                lines = [line.strip() for line in content.split('\n') if line.strip()]
                if lines:
                    title = lines[0]
                    page_content = ' '.join(lines[1:]) if len(lines) > 1 else content
                    
                    # Only add if content is meaningful
                    cleaned_content = clean_page_content(page_content)
                    if len(cleaned_content) > 5 and not cleaned_content.lower().startswith('page'):
                        pages.append({
                            'pageNumber': page_num,
                            'headline': title,
                            'content': cleaned_content
                        })
        except ValueError:
            continue
    
    if pages:
        pages.sort(key=lambda x: x['pageNumber'])
        # Only return if we have meaningful content
        if has_meaningful_content(pages):
            return pages
    
    # Method 2: Look for numbered sections
    numbered_pattern = r'(\d+)\.\s*(.*?)(?=(?:\d+\.|\Z))'
    matches = re.findall(numbered_pattern, story, re.DOTALL)
    
    for page_num, content in matches:
        try:
            page_num = int(page_num)
            if 1 <= page_num <= requested_pages:
                lines = [line.strip() for line in content.split('\n') if line.strip()]
                if lines:
                    title = lines[0] if len(lines[0]) < 50 else f"Page {page_num}"
                    page_content = ' '.join(lines[1:]) if len(lines) > 1 else content
                    
                    # Only add if content is meaningful
                    cleaned_content = clean_page_content(page_content)
                    if len(cleaned_content) > 5 and not cleaned_content.lower().startswith('page'):
                        pages.append({
                            'pageNumber': page_num,
                            'headline': title,
                            'content': cleaned_content
                        })
        except ValueError:
            continue
    
    if pages:
        pages.sort(key=lambda x: x['pageNumber'])
        # Only return if we have meaningful content
        if has_meaningful_content(pages):
            return pages
    
    # Method 3: If we have some content but not in expected format, try to work with it
    if story.strip() and len(story.strip()) > 20:
        # Try to extract meaningful sentences
        sentences = re.split(r'[.!?]+', story.strip())
        meaningful_sentences = [s.strip() for s in sentences if s.strip() and len(s.strip()) > 5]
        
        if meaningful_sentences:
            # Create pages from the meaningful content we have
            sentences_per_page = max(2, len(meaningful_sentences) // requested_pages)
            for i in range(requested_pages):
                start_idx = i * sentences_per_page
                end_idx = min((i + 1) * sentences_per_page, len(meaningful_sentences))
                if start_idx < len(meaningful_sentences):
                    page_content = '. '.join(meaningful_sentences[start_idx:end_idx]) + '.'
                    if page_content and len(page_content) > 5:
                        pages.append({
                            'pageNumber': i + 1,
                            'headline': f"Page {i + 1}",
                            'content': clean_page_content(page_content)
                        })
        
        if pages and has_meaningful_content(pages):
            return pages
    
    # Method 4: Split by paragraphs
    return parse_by_paragraphs(story, requested_pages)

def parse_by_paragraphs(story, requested_pages):
    """Fallback: split story into paragraphs for pages"""
    pages = []
    
    # First try to split by double newlines (paragraphs)
    paragraphs = [p.strip() for p in story.split('\n\n') if p.strip() and len(p.strip()) > 5]
    
    # If not enough paragraphs, try single newlines
    if len(paragraphs) < requested_pages:
        paragraphs = [p.strip() for p in story.split('\n') if p.strip() and len(p.strip()) > 5]
    
    # If still not enough, split by sentences
    if len(paragraphs) < requested_pages:
        sentences = re.split(r'[.!?]+', story)
        paragraphs = []
        current_para = []
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence and len(sentence) > 3:
                current_para.append(sentence)
                if len(current_para) >= 2:  # 2 sentences per paragraph
                    paragraphs.append(' '.join(current_para) + '.')
                    current_para = []
        if current_para:
            paragraphs.append(' '.join(current_para) + '.')
    
    # If we still don't have enough content, treat the whole story as one page and split it
    if len(paragraphs) < requested_pages and story.strip():
        if len(paragraphs) == 0:
            # Split the whole story into roughly equal parts
            words = story.split()
            words_per_page = max(10, len(words) // requested_pages)
            for i in range(requested_pages):
                start_idx = i * words_per_page
                end_idx = min((i + 1) * words_per_page, len(words))
                if start_idx < len(words):
                    page_content = ' '.join(words[start_idx:end_idx])
                    if page_content:
                        paragraphs.append(page_content)
    
    for i in range(min(requested_pages, len(paragraphs))):
        pages.append({
            'pageNumber': i + 1,
            'headline': f"Page {i + 1}",
            'content': clean_page_content(paragraphs[i])
        })
    
    return pages

def clean_story_text(story, original_prompt):
    """Clean generated story text"""
    # Remove the prompt if it's at the beginning
    if story.startswith(original_prompt):
        story = story[len(original_prompt):].strip()
    
    # Remove common artifacts
    artifacts = [
        'write a complete story',
        'all rights reserved', 
        'copyright',
        'output format:',
        'writing instructions:',
        'story structure:',
        'now write the story:'
    ]
    
    for artifact in artifacts:
        story = re.sub(re.escape(artifact), '', story, flags=re.IGNORECASE)
    
    # Clean up whitespace
    story = re.sub(r'\n\s*\n', '\n\n', story)
    story = story.strip()
    
    return story

def clean_page_content(content):
    """Clean individual page content"""
    if not content:
        return ""
    
    # Remove extra whitespace
    content = re.sub(r'\s+', ' ', content)
    content = content.strip()
    
    # Ensure proper capitalization and punctuation
    if content and len(content) > 1:
        content = content[0].upper() + content[1:]
        if not content.endswith(('.', '!', '?')):
            content += '.'
    
    return content

def has_meaningful_content(pages):
    """Check if pages have meaningful content"""
    if not pages:
        return False
    
    meaningful_pages = 0
    for page in pages:
        content = page.get('content', '')
        # Allow slightly shorter content if it's meaningful
        if len(content) < 5:
            continue
        # Check for repetitive or placeholder content
        if 'write a complete story' in content.lower() or 'story structure' in content.lower():
            continue
        # Count as meaningful if it passes basic checks
        if not content.lower().startswith('page') or len(content) > 20:
            meaningful_pages += 1
    
    # Consider meaningful if at least half the requested pages are good
    return meaningful_pages >= max(1, len(pages) // 2)

def ensure_page_count(pages, requested_pages, character_name, story_type, theme):
    """Ensure we have exactly the requested number of pages"""
    current_count = len(pages)
    
    if current_count == requested_pages:
        return pages
    
    if current_count > requested_pages:
        return pages[:requested_pages]
    
    # Add missing pages
    while len(pages) < requested_pages:
        page_num = len(pages) + 1
        pages.append(create_fallback_page(page_num, character_name, story_type, theme))
    
    return pages

def create_fallback_pages(character_name, story_idea, story_type, theme, page_count):
    """Create fallback pages when generation fails"""
    base_stories = {
        'ADVENTURE': [
            f"{character_name} was excited about their adventure. One day, they discovered {story_idea}.",
            f"As {character_name} explored further, they met a friendly {story_idea.split(' ')[-1] if 'creature' in story_idea else 'creature'} who needed help.",
            f"Working together, {character_name} and their new friend faced challenges that tested their {theme}.",
            f"{character_name} bravely helped their new friend, and they became best friends forever."
        ],
        'EDUCATIONAL': [
            f"{character_name} was always curious about the world. Today, they wanted to learn about {story_idea}.",
            f"They discovered amazing facts and met wise teachers who shared their knowledge with {character_name}. The theme of {theme} was woven throughout their learning.",
            f"{character_name} practiced what they learned and created something wonderful using their new skills, understanding the value of {theme}.",
            f"Proud of their achievement, {character_name} shared their knowledge with friends, making learning fun for everyone and spreading {theme}."
        ],
        'BEDTIME': [
            f"As the moon rose, {character_name} got ready for bed, thinking about {story_idea}.",
            f"In their dreams, {character_name} met a friendly {story_idea.split(' ')[-1] if 'creature' in story_idea else 'creature'} who taught them about {theme}.",
            f"Together, they explored a magical dream world where friendship and kindness were cherished.",
            f"Wrapped in cozy moonlight, {character_name} drifted into the most restful sleep ever, feeling happy about their dream."
        ]
    }
    
    template = base_stories.get(story_type.upper(), base_stories['ADVENTURE'])
    pages = []
    
    for i in range(min(page_count, len(template))):
        pages.append({
            'pageNumber': i + 1,
            'headline': f"Page {i + 1}",
            'content': template[i]
        })
    
    return pages

def create_fallback_page(page_num, character_name, story_type, theme):
    """Create a single fallback page"""
    content_templates = [
        f"{character_name} continued their wonderful {story_type.lower()} journey, discovering new wonders at every turn, learning about {theme}.",
        f"The world seemed full of magic and possibilities as {character_name} explored with curiosity and bravery, always keeping {theme} in mind.",
        f"{character_name} learned that {theme} and courage can solve any challenge they might face.",
        f"With new friends by their side, {character_name} knew this was just the beginning of amazing adventures where {theme} would guide them."
    ]
    
    template_index = (page_num - 1) % len(content_templates)
    
    return {
        'pageNumber': page_num,
        'headline': f"Page {page_num}",
        'content': content_templates[template_index]
    }
    
@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy', 
        'model_loaded': not model_loading and pipe is not None,
        'model_loading': model_loading,
        'model_load_error': model_load_error,
        'text_model_loaded': not text_model_loading and text_generator is not None,
        'text_model_loading': text_model_loading,
        'text_model_load_error': text_model_load_error,
        'hf_token_set': os.getenv("HF_TOKEN") is not None,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    })

@app.route('/public-check', methods=['GET'])
def public_check():
    return jsonify({
        'status': 'Server is publicly accessible!',
        'timestamp': datetime.datetime.now().isoformat(),
        'model_status': 'loaded' if not model_loading and pipe is not None else 'loading',
        'text_model_status': 'loaded' if not text_model_loading and text_generator is not None else 'loading',
        'message': 'Railway deployment is working!'
    })

def monitor_loading():
    """Monitor model loading progress"""
    print("\n⏳ Monitoring model loading progress...")
    timeout = 900  # 15 minutes for Railway (slower downloads)
    start = time.time()
    
    while model_loading or text_model_loading:
        elapsed = time.time() - start
        
        if elapsed > timeout:
            print("\n⚠ WARNING: Model loading taking longer than expected (>15 minutes)")
            print("This might indicate a problem. Check Railway logs.")
            break
        
        status_parts = []
        if model_loading:
            status_parts.append("SD Model: Loading...")
        else:
            status_parts.append("SD Model: ✓ Ready")
            
        if text_model_loading:
            status_parts.append("Text Model: Loading...")
        else:
            status_parts.append("Text Model: ✓ Ready")
        
        print(f"[{int(elapsed)}s] {' | '.join(status_parts)}", end='\r')
        time.sleep(3)
    
    print("\n")

def run_server(port=5000, use_ngrok=False, enable_text_model=True):
    """Run the Flask server optimized for Railway deployment"""
    print("\n" + "="*80)
    print("FLUX IMAGE GENERATION SERVER (RAILWAY OPTIMIZED)")
    print("="*80)
    print(f"Starting server on port {port}...")
    
    if not os.getenv("HF_TOKEN"):
        print("\n⚠ WARNING: HF_TOKEN environment variable not set!")
        print("Set it in Railway dashboard for gated models.\n")
    
    # Load image model first (SEQUENTIAL LOADING for Railway)
    print("\n🔄 SEQUENTIAL LOADING MODE (Railway optimized)")
    print("Loading models one at a time to minimize memory usage...\n")
    
    model_thread = threading.Thread(target=load_model, daemon=True)
    model_thread.start()
    
    if enable_text_model:
        print("✓ Text model will load AFTER image model completes")
        text_model_thread = threading.Thread(target=load_text_model, daemon=True)
        text_model_thread.start()
    else:
        print("ℹ Text model disabled (use --enable-text to enable)")
        global text_model_loading, text_generator
        text_model_loading = False
        text_generator = None
    
    # Monitor loading
    monitor_thread = threading.Thread(target=monitor_loading, daemon=True)
    monitor_thread.start()
    
    if use_ngrok:
        try:
            public_url = ngrok.connect(addr=f"localhost:{port}")
            print(f"\n🌐 Public URL: {public_url}")
        except Exception as e:
            print(f"\n✗ Error setting up ngrok: {e}")
            return
    
    print("\n" + "="*80)
    print("SERVER ENDPOINTS")
    print("="*80)
    print(f"Local:        http://localhost:{port}")
    if os.getenv("RAILWAY_STATIC_URL"):
        print(f"Railway:      https://{os.getenv('RAILWAY_STATIC_URL')}")
    print(f"\nHealth:       /health")
    print(f"Public Check: /public-check")
    print(f"Image Gen:    POST /generate")
    print(f"Story Gen:    POST /generate-story")
    print("="*80)
    print("\n✓ Server starting. Models loading in background...")
    print("Check /health endpoint to monitor loading status.\n")
    
    # Reduce Flask logging verbosity
    log = logging.getLogger('werkzeug')
    log.setLevel(logging.WARNING)
    
    # Get port from Railway environment if available
    railway_port = os.getenv("PORT", port)
    
    app.run(host='0.0.0.0', port=int(railway_port), debug=False, use_reloader=False)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run FLUX image generation server (Railway optimized)')
    parser.add_argument('--port', type=int, default=5000, help='Port to run the server on')
    parser.add_argument('--ngrok', action='store_true', help='Expose server publicly via ngrok')
    parser.add_argument('--enable-text', action='store_true', default=True, help='Enable text generation model')
    parser.add_argument('--no-text', action='store_true', help='Disable text generation to save memory')
    
    args = parser.parse_args()
    
    # Handle text model flag
    enable_text = args.enable_text and not args.no_text
    
    try:
        run_server(args.port, args.ngrok, enable_text)
    except KeyboardInterrupt:
        print("\n\n" + "="*80)
        print("SHUTTING DOWN SERVER")
        print("="*80)
        if args.ngrok:
            try:
                ngrok.kill()
            except:
                pass
        print("✓ Server stopped successfully\n")
    except Exception as e:
        print(f"\n✗ Server error: {e}")
        traceback.print_exc()
        if args.ngrok:
            try:
                ngrok.kill()
            except:
                pass

