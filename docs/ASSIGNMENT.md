# backend-take-home

## The backend 'take home' assignment

As an employee working for OpenVision, you will be working on the forefront of the AI revolution. Our highly collaborative platform allows our customers to accelerate their AI innovations. Making computer vision more accessible so everyone can see a smarter world.

This assignment was designed to test if you have the technical skills to become an OpenVision engineer. Will you pick up the gauntlet and show that you are up for the challenge?

The goal of the assignment is threefold:

* Check your current level of relevant technical skills (if present on your CV)
* Gauge how fast you can adapt to new technologies (if not present on your CV)
* In case some parts of the assignment are missing in your solution, we know on which points we can train you in case you are hired

If you have any questions, please contact Wouter Vermeiren (<wouter.vermeiren@openvision.ai>)

## Introduction

### Timeline

You have 1 week from receiving this email to submit your entry. We expect your submission to work out of the box. The submission should be testable via `docker`.

### Mandatory files

```README.md```

This file should be usable by any of our developers to continue working on your submission.

```design.md```

Document the design of your application as if you are writing a proposal for our architect.

```remarks.md```

If you have any special messages to share with us, perhaps there are things you want to warn us about in your application? Things you could not do because you ran out of time? Or … ?

### Mandatory libraries

```requirements.txt
Python >= 3.11
FastAPI
AsyncIO
```

## Assignment

```You should assume that this is a feature you are working on that will end up in our product.```

Create an application that runs an inference server. This application should have an endpoint that accepts images and returns a prediction. It should also have an endpoint that returns some statistics about the prediction requests (like total_count, throughput, …).
The service should be optimized for latency. Multiple requests can happen in parallel.
