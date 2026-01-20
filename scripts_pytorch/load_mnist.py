import gzip
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from influence_pytorch.dataset import DataSet, DataSets


import torchvision
import torchvision.transforms as transforms
TORCHVISION_AVAILABLE = True



def _read32(bytestream):
    """Read 4 bytes as 32-bit integer."""
    dt = np.dtype(np.uint32).newbyteorder('>')
    return np.frombuffer(bytestream.read(4), dtype=dt)[0]


def extract_images(f):
    """Extract the images into a 4D uint8 np array [index, y, x, depth]."""
    print('Extracting', f.name)
    with gzip.GzipFile(fileobj=f) as bytestream:
        magic = _read32(bytestream)
        if magic != 2051:
            raise ValueError(f'Invalid magic number {magic} in MNIST image file: {f.name}')
        num_images = _read32(bytestream)
        rows = _read32(bytestream)
        cols = _read32(bytestream)
        buf = bytestream.read(rows * cols * num_images)
        data = np.frombuffer(buf, dtype=np.uint8)
        data = data.reshape(num_images, rows, cols, 1)
        return data


def extract_labels(f, one_hot=False, num_classes=10):
    """Extract the labels into a 1D uint8 np array [index]."""
    print('Extracting', f.name)
    with gzip.GzipFile(fileobj=f) as bytestream:
        magic = _read32(bytestream)
        if magic != 2049:
            raise ValueError(f'Invalid magic number {magic} in MNIST label file: {f.name}')
        num_items = _read32(bytestream)
        buf = bytestream.read(num_items)
        labels = np.frombuffer(buf, dtype=np.uint8)
        if one_hot:
            return dense_to_one_hot(labels, num_classes)
        return labels


def dense_to_one_hot(labels_dense, num_classes):
    """Convert class labels from scalars to one-hot vectors."""
    num_labels = labels_dense.shape[0]
    index_offset = np.arange(num_labels) * num_classes
    labels_one_hot = np.zeros((num_labels, num_classes))
    labels_one_hot.flat[index_offset + labels_dense.ravel()] = 1
    return labels_one_hot


def download_mnist(data_dir):
    """
    Download MNIST dataset if not already present.
    Uses multiple fallback methods.

    Args:
        data_dir: Directory to save MNIST data files
    """
    os.makedirs(data_dir, exist_ok=True)

    # Method 1: torchvision
    if TORCHVISION_AVAILABLE:
        train_dataset = torchvision.datasets.MNIST(
            root=data_dir,
            train=True,
            download=True,
            transform=None
        )
        test_dataset = torchvision.datasets.MNIST(
            root=data_dir,
            train=False,
            download=True,
            transform=None
        )
        print('Successfully downloaded MNIST using torchvision')
        return

    # Method 2: mirrors
    mirrors = [
        'https://ossci-datasets.s3.amazonaws.com/mnist/',
        'https://github.com/cvdfoundation/mnist/raw/main/',
    ]

    files = [
        'train-images-idx3-ubyte.gz',
        'train-labels-idx1-ubyte.gz',
        't10k-images-idx3-ubyte.gz',
        't10k-labels-idx1-ubyte.gz'
    ]

    import urllib.request

    for base_url in mirrors:
        success = True
        for filename in files:
            filepath = os.path.join(data_dir, filename)
            if os.path.exists(filepath):
                continue

            try:
                urllib.request.urlretrieve(base_url + filename, filepath)
            except Exception as e:
                success = False
                break

        if success:
            return

    raise RuntimeError('Could not download MNIST dataset')


def load_mnist_from_torchvision(data_dir, train_size=55000, validation_size=5000):

    # Load datasets
    train_dataset = torchvision.datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=None
    )
    test_dataset = torchvision.datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=None
    )

    train_images = train_dataset.data.numpy()
    train_labels = train_dataset.targets.numpy()
    test_images = test_dataset.data.numpy()
    test_labels = test_dataset.targets.numpy()

    train_images = train_images.astype(np.float32) / 255.0
    test_images = test_images.astype(np.float32) / 255.0
    train_images = train_images.reshape(train_images.shape[0], -1)
    test_images = test_images.reshape(test_images.shape[0], -1)

    validation_images = train_images[:validation_size]
    validation_labels = train_labels[:validation_size]
    train_images = train_images[validation_size:validation_size + train_size]
    train_labels = train_labels[validation_size:validation_size + train_size]

    train = DataSet(train_images, train_labels)
    validation = DataSet(validation_images, validation_labels)
    test = DataSet(test_images, test_labels)

    return DataSets(train=train, validation=validation, test=test)


def load_mnist(data_dir='data', train_size=55000, validation_size=5000):
    # Method 1: torchvision
    if TORCHVISION_AVAILABLE:
        return load_mnist_from_torchvision(data_dir, train_size, validation_size)

    # Method 2: download
    download_mnist(data_dir)

    TRAIN_IMAGES = 'train-images-idx3-ubyte.gz'
    TRAIN_LABELS = 'train-labels-idx1-ubyte.gz'
    TEST_IMAGES = 't10k-images-idx3-ubyte.gz'
    TEST_LABELS = 't10k-labels-idx1-ubyte.gz'

    # Load training data
    with open(os.path.join(data_dir, TRAIN_IMAGES), 'rb') as f:
        train_images = extract_images(f)

    with open(os.path.join(data_dir, TRAIN_LABELS), 'rb') as f:
        train_labels = extract_labels(f)

    # Load test data
    with open(os.path.join(data_dir, TEST_IMAGES), 'rb') as f:
        test_images = extract_images(f)

    with open(os.path.join(data_dir, TEST_LABELS), 'rb') as f:
        test_labels = extract_labels(f)

    train_images = train_images.astype(np.float32) / 255.0
    test_images = test_images.astype(np.float32) / 255.0

    train_images = train_images.reshape(train_images.shape[0], -1)
    test_images = test_images.reshape(test_images.shape[0], -1)

    validation_images = train_images[:validation_size]
    validation_labels = train_labels[:validation_size]
    train_images = train_images[validation_size:validation_size + train_size]
    train_labels = train_labels[validation_size:validation_size + train_size]

    train = DataSet(train_images, train_labels)
    validation = DataSet(validation_images, validation_labels)
    test = DataSet(test_images, test_labels)

    return DataSets(train=train, validation=validation, test=test)


def load_small_mnist(data_dir='data', num_train=5000, num_test=1000):
    data_sets = load_mnist(data_dir, train_size=num_train, validation_size=0)

    test_indices = np.random.choice(data_sets.test.num_examples, num_test, replace=False)
    test_x = data_sets.test.x[test_indices]
    test_labels = data_sets.test.labels[test_indices]

    small_test = DataSet(test_x, test_labels)

    return DataSets(
        train=data_sets.train,
        validation=data_sets.validation,
        test=small_test
    )


if __name__ == '__main__':
    print("Loading MNIST dataset")
    data_sets = load_mnist('../data')
