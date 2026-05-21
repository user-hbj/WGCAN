
# def display_an_example(model, image_list, dataset, index):
#     """
#     Display a single example
#     """
#     model.eval()
#     with torch.no_grad():
#         image, ground_truth = make_batch_test(dataset, np.expand_dims(dataset['X_Y_map'][index], 0))
#         y_hat = model(image)
#         y_hat = torch.clamp(y_hat, min=0.0, max=1.0)
    
#         # Convert from torch tensor to numpy
#         y_hat = y_hat.squeeze().cpu().numpy().transpose((1, 2, 0))
#         ground_truth = ground_truth.squeeze().cpu().numpy().transpose((1, 2, 0))
    
#     x_path = image_list.iloc[index][0][1:] # remove the "." in the name   
#     image_to_display = post_process(rawpy.imread(data_path + x_path))
#     fig=plt.figure(figsize=(30, 10))
    
#     fig.add_subplot(1, 3, 1)
#     plt.imshow(image_to_display, vmin=0, vmax=1)
#     plt.title('Original image')
#     plt.axis('off')
#     plt.grid(b=None)
    
#     fig.add_subplot(1, 3, 2)
#     plt.imshow(y_hat, vmin=0, vmax=1)
#     plt.title('Denoised by model')
#     plt.axis('off')
#     plt.grid(b=None)
    
#     fig.add_subplot(1, 3, 3)
#     plt.imshow(ground_truth, vmin=0, vmax=1)
#     plt.title('Ground Truth')
#     plt.axis('off')
#     plt.grid(b=None)

#     plt.show()