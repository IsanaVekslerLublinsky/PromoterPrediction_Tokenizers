import os
import tempfile
import subprocess
import pandas as pd
import random
from Bio import SeqIO
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import WhitespaceSplit

def exchange_segments(dna_sequence, segment_length=24, num_exchanges=8):
    """
    Implements the Positive-Promoter-Shuffled strategy:
    Divides sequence into segments and shuffles specific ones.
    See paper section 2.1.1.
    """
    segments = [dna_sequence[i:i + segment_length] for i in range(0, len(dna_sequence), segment_length)]
    # Ensure we don't crash if sequence is slightly shorter/longer, though expected is 600
    if len(segments) < num_exchanges:
        return dna_sequence # Fallback or raise error

    # Select and shuffle segments
    indices = random.sample(range(len(segments)), num_exchanges)
    shuffled_segments = [segments[i] for i in indices]
    random.shuffle(shuffled_segments)

    for i, idx in enumerate(indices):
        # Internal shuffling of the nucleotides within the segment (based on paper description of 'shuffling')
        # Note: The code you uploaded does internal shuffle: ''.join(random.sample(...))
        segments[idx] = ''.join(random.sample(shuffled_segments[i], len(shuffled_segments[i])))

    return ''.join(segments)


def get_dog_data_with_negatives(dog_fasta_path, train_csv_path, negative_strategy='shuffled', genome_fasta_path=None):
    """
    1. Gets filtered Positive Dog sequences (Singletons).
    2. Generates Negative sequences based on the strategy.
    3. Returns a balanced DataFrame (True_label 0 and 1).
    """
    # 1. Get Positives (Reuse existing logic)
    # We call the internal function (or paste the logic here) to get the clean positives
    # Assuming get_dog_data_filtered returns a DF with 'seq' and 'True_label'=1
    pos_df = get_dog_data_filtered(dog_fasta_path, train_csv_path)
    pos_seqs = pos_df['seq'].tolist()

    neg_seqs = []

    print(f"Generating negatives using strategy: {negative_strategy}")

    # 2. Generate Negatives
    if negative_strategy == 'shuffled':
        # Apply exchange_segments to each positive sequence
        for seq in pos_seqs:
            neg_seq = exchange_segments(seq, segment_length=24, num_exchanges=8)
            neg_seqs.append(neg_seq)

    elif negative_strategy == 'random':
        if genome_fasta_path is None:
            raise ValueError("genome_fasta_path is required for 'random' strategy")

        print(f"Loading Dog Genome from {genome_fasta_path}...")
        genome_dict = SeqIO.to_dict(SeqIO.parse(genome_fasta_path, "fasta"))

        # Simple Random Logic:
        # Pick random chromosome, random index, ensure valid letters.
        # Ideally check distance from known positives, but for simplicity we sample randomly
        # assuming collisions are rare in a whole genome.
        target_count = len(pos_seqs)
        chromosomes = list(genome_dict.keys())

        while len(neg_seqs) < target_count:
            chrom = random.choice(chromosomes)
            seq_record = genome_dict[chrom]
            seq_len = len(seq_record)

            if seq_len < 650: continue

            # Random start index
            start = random.randint(0, seq_len - 601)
            candidate = str(seq_record.seq[start:start+601]).upper()

            # Filter 'N'
            if 'N' not in candidate:
                neg_seqs.append(candidate)

    # 3. Combine
    pos_df['True_label'] = 1
    neg_df = pd.DataFrame({'seq': neg_seqs, 'organism': 'dog', 'True_label': 0})

    combined_df = pd.concat([pos_df, neg_df], ignore_index=True)

    # Shuffle the dataset
    combined_df = combined_df.sample(frac=1).reset_index(drop=True)

    print(f"Final Dog Dataset: {len(combined_df)} sequences ({len(pos_df)} Pos, {len(neg_df)} Neg)")
    return combined_df


def get_dog_data_filtered(dog_fasta_path, train_csv_path, cdhit_cmd="cd-hit-est"):
    """
    Filters dog promoters:
    1. Removes sequences with 'N'.
    2. Runs CD-HIT-EST against the training set (positive_data.csv).
    3. Returns only dog sequences that form single-member clusters (no overlap with train).
    """
    print(f"Processing Dog data from {dog_fasta_path}...")

    # 1. Load Dog sequences and filter 'N'
    dog_seqs = []
    with open(dog_fasta_path, "r") as handle:
        for record in SeqIO.parse(handle, "fasta"):
            seq_str = str(record.seq).upper()
            if 'N' not in seq_str:
                dog_seqs.append({'id': record.id, 'seq': seq_str, 'type': 'dog'})

    print(f"Dog sequences after removing 'N': {len(dog_seqs)}")

    # 2. Load Training sequences
    train_df = pd.read_csv(train_csv_path)
    train_seqs = []
    for _, row in train_df.iterrows():
        train_seqs.append({'id': f"train_{row['ID']}", 'seq': row['seq'], 'type': 'train'})

    # 3. Create temp FASTA for CD-HIT (Dog + Train)
    all_seqs = dog_seqs + train_seqs

    with tempfile.NamedTemporaryFile(mode='w', suffix='.fasta', delete=False) as tmp_in, \
            tempfile.NamedTemporaryFile(mode='w', suffix='.clstr', delete=False) as tmp_out:

        input_fasta = tmp_in.name
        output_result = tmp_out.name  # CD-HIT output prefix

        # Write combined FASTA
        for item in all_seqs:
            tmp_in.write(f">{item['id']}\n{item['seq']}\n")
        tmp_in.close()
        tmp_out.close() # Close to allow CD-HIT to write

        # Run CD-HIT-EST
        # -c 0.8: 80% identity
        # -n 5: word size for 0.8 threshold
        # -M 16000: Memory
        cmd = [cdhit_cmd, "-i", input_fasta, "-o", output_result, "-c", "0.8", "-n", "5", "-M", "16000", "-T", "0"]

        print("Running CD-HIT-EST (this may take a few minutes)...")
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except FileNotFoundError:
            raise FileNotFoundError("cd-hit-est command not found. Please ensure it is installed in your environment.")
        except subprocess.CalledProcessError as e:
            print(f"Error running CD-HIT: {e}")
            raise

        # 4. Parse CD-HIT .clstr output
        # We need clusters that contain ONLY ONE sequence, and that sequence must be a 'dog' sequence.

        clstr_file = output_result + ".clstr"
        final_dog_seqs = []

        current_cluster_ids = []

        with open(clstr_file, 'r') as f:
            for line in f:
                if line.startswith(">Cluster"):
                    # Process previous cluster
                    if len(current_cluster_ids) == 1:
                        seq_id = current_cluster_ids[0]
                        # If the single member is a dog sequence (not starting with 'train_')
                        if not seq_id.startswith("train_"):
                            # Find the sequence content
                            # (Inefficient search, but okay for this scale. Optimization: Dict lookup)
                            original_seq = next(s['seq'] for s in dog_seqs if s['id'] == seq_id)
                            final_dog_seqs.append(original_seq)

                    current_cluster_ids = []
                else:
                    # Line format: 0	601nt, >seq_id... *
                    # Extract ID between > and ...
                    parts = line.split('>')
                    if len(parts) > 1:
                        seq_id = parts[1].split('.')[0]
                        current_cluster_ids.append(seq_id)

            # Process last cluster
            if len(current_cluster_ids) == 1:
                seq_id = current_cluster_ids[0]
                if not seq_id.startswith("train_"):
                    original_seq = next(s['seq'] for s in dog_seqs if s['id'] == seq_id)
                    final_dog_seqs.append(original_seq)

        # Cleanup temp files
        os.remove(input_fasta)
        os.remove(output_result)
        os.remove(clstr_file)

        print(f"Final retained Dog sequences (singletons): {len(final_dog_seqs)}")

        # Create a DataFrame structure compatible with the pipeline
        return pd.DataFrame({'seq': final_dog_seqs, 'organism': 'dog', 'True_label': 1}) # All are positive promoters

def train_character_tokenizer(sequences, vocab_size=50): # Small vocab for chars
    """
    Trains a character-level tokenizer (WordLevel treating each char as a word).
    Since we need ACGTN, we effectively split by character.
    """
    print("Training Character-level tokenizer...")
    # Trick: Insert spaces between characters to treat them as words for WordLevel trainer
    spaced_seqs = [" ".join(list(seq)) for seq in sequences]

    tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = WhitespaceSplit() # Split by the spaces we added

    trainer = WordLevelTrainer(
        vocab_size=vocab_size,
        special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    )

    tokenizer.train_from_iterator(spaced_seqs, trainer=trainer)
    return tokenizer