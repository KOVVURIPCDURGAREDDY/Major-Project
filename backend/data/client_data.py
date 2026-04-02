"""
backend/data/client_data.py
Simulated on-device text corpora for 5 mobile keyboard users.
In a real deployment, raw text NEVER leaves the device.
"""

CLIENT_TEXTS = [
    # Client 1 : Social / Casual
    """
    how are you doing today i am doing great thanks for asking
    i want to go to the mall today do you want to come with me
    i love spending time with my friends and family every weekend
    can you send me the photo from yesterday please thank you
    i am going to the gym today do you want to join me later
    let me know if you want to meet up for coffee this afternoon
    how are you feeling today are you doing better now i hope so
    i had a great time yesterday thanks so much for everything
    the weather is really nice today let us go for a walk outside
    please send me the file when you get a chance thank you so much
    i am so happy to hear that everything is going well for you
    do you want to go out for dinner tonight i know a great place
    how are you today i hope you are having a wonderful day
    i want to go to the park and enjoy the nice weather outside
    did you see the game last night it was absolutely incredible
    i cannot believe how fast the weekend went by it was so fun
    are you free this evening we should catch up over some coffee
    i just got back from the store and i am so tired right now
    my sister is visiting this weekend i am really excited to see her
    we should plan a road trip sometime soon that would be amazing
    i miss hanging out with everyone we need to make plans soon
    the concert last night was so good i had the best time ever
    can you believe the traffic today it took me an hour to get home
    i am thinking about getting a new phone what do you recommend
    let us grab lunch tomorrow i know a really good place nearby
    """,

    # Client 2 : Professional / Work
    """
    please send me the report by end of day today if possible
    i will be in the meeting from two to four this afternoon
    can you review the document and send your feedback please
    the project deadline is next friday please keep that in mind
    i need to schedule a call with the team for tomorrow morning
    please update the status of the task in the project tracker
    the client meeting is confirmed for thursday at ten am
    please share the latest version of the presentation file
    i will send you the updated report as soon as it is ready
    can we reschedule the meeting to the following week please
    the budget proposal needs to be approved before the deadline
    please make sure the document is reviewed before the meeting
    i will be out of office on monday and tuesday this week
    the quarterly review meeting is scheduled for next wednesday
    please send the report to all the team members today
    the stakeholder presentation is ready for your final review
    i have attached the invoice please process it at your earliest
    the contract has been signed and the project can now begin
    please confirm your availability for the strategy session
    the team has completed the milestone ahead of schedule
    i need the financial summary before the board meeting tomorrow
    the client has approved the proposal we can proceed now
    please coordinate with the design team on the new branding
    the annual performance reviews are due by end of this month
    we need to align on the roadmap before the sprint planning
    """,

    # Client 3 : Tech / Developer
    """
    i need to fix the bug in the authentication module today
    the server is down and we need to restart it immediately
    please push the code to the main branch after testing it
    the build failed because of a missing dependency in the file
    i am working on the machine learning model for next word prediction
    the database query is taking too long and needs to be optimized
    please write unit tests for the new feature before merging it
    the api endpoint is returning a five hundred error code
    i need to update the docker container with the latest image
    the neural network model needs more training data to improve
    can you review the pull request i submitted yesterday please
    the deployment pipeline is broken and needs to be fixed now
    i am implementing a federated learning system for the keyboard
    the model is training and the loss is going down every epoch
    the gradient descent is converging faster with the new learning rate
    i need to refactor the data preprocessing pipeline for efficiency
    the transformer architecture outperforms the recurrent model here
    please merge the feature branch after the code review is done
    the kubernetes cluster needs to be scaled up for the load test
    i am debugging the memory leak in the inference service today
    the attention mechanism significantly improves prediction accuracy
    we need to add rate limiting to the api before the release
    the model checkpoint was saved successfully after training
    i am writing the documentation for the new federated learning module
    the privacy budget needs to be carefully managed in this system
    """,

    # Client 4 : Food / Lifestyle
    """
    i want to cook pasta for dinner tonight do you have a recipe
    the restaurant was amazing the food was really delicious there
    i made a salad with fresh vegetables from the market today
    do you know a good recipe for chocolate cake i want to try it
    i love eating healthy food every day it makes me feel good
    the pizza was so good last night we should order it again soon
    i am going to try a new recipe for soup this weekend
    the coffee shop near my house makes the best latte in the city
    i want to bake cookies for the party this saturday afternoon
    do you want to go to the farmers market this sunday morning
    i made homemade bread today and it turned out really well
    the smoothie i made this morning was absolutely delicious today
    i love cooking new recipes and trying different types of food
    the avocado toast i had for breakfast was so good this morning
    i am trying to eat more plant based meals this month
    the new vegan restaurant downtown has incredible food options
    i made a big batch of meal prep on sunday for the whole week
    the sourdough starter i have been growing is finally ready
    i want to try making sushi at home this weekend for fun
    the farmers market had the most beautiful fresh produce today
    i am obsessed with this new matcha latte recipe i found online
    the homemade granola i made is so much better than store bought
    i want to host a dinner party next month and try new recipes
    the air fryer has completely changed the way i cook at home
    i love experimenting with spices and flavors from different cuisines
    """,

    # Client 5 : Travel / General
    """
    i am planning a trip to paris next month i am so excited
    the flight is booked and the hotel is confirmed for the trip
    i want to visit the eiffel tower and the louvre museum there
    the train from london to paris takes about two and a half hours
    i need to pack my bags and get ready for the journey tomorrow
    do you have any recommendations for restaurants in new york
    the weather in london is usually cold and rainy in the winter
    i am going to explore the local culture and try new foods there
    the hotel is close to the beach and has a beautiful ocean view
    i want to take lots of photos during my trip to remember it
    the best time to visit japan is during the cherry blossom season
    i am so excited about my upcoming vacation i cannot wait to go
    i love to travel and explore new places around the world
    the road trip through the national parks was absolutely breathtaking
    i am planning to backpack through southeast asia next year
    the local street food in bangkok was the best i have ever had
    i need to renew my passport before the international trip
    the hostel i stayed at in barcelona was amazing and very affordable
    i want to learn a few phrases in the local language before i go
    the sunrise at the grand canyon was one of the most beautiful sights
    i am thinking about doing a solo trip to iceland this winter
    the northern lights in norway were absolutely magical to witness
    i love discovering hidden gems in every city i visit on my travels
    the cultural festivals in india are vibrant and full of energy
    i want to visit every continent before i turn forty that is my goal
    """,
]

CLIENT_PERSONAS = [
    'Social / Casual',
    'Professional / Work',
    'Tech / Developer',
    'Food / Lifestyle',
    'Travel / General',
]
